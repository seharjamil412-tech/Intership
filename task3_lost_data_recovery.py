"""
=============================================================
TASK 3: LOST DATA RECOVERY SIMULATION
=============================================================
Simulates file deletion and recovery on FAT32/NTFS-like
file systems using Python in a safe test environment.

Tools simulated: Recuva-style metadata scan + TestDisk-style
file carving from raw disk image.

Approach:
  1. Build a virtual FAT32 disk image
  2. Write several files to it (text, images, documents)
  3. "Delete" files (mark directory entries as free)
  4. Run two recovery passes:
       Pass A — Directory Entry Recovery  (like Recuva)
       Pass B — File Signature Carving    (like TestDisk/PhotoRec)
  5. Compare recovered files against originals (MD5 hash)
  6. Print a full recovery report
=============================================================
"""

import os
import io
import struct
import hashlib
import shutil
import random
import string
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
#  CONSTANTS  (FAT32-like layout)
# ─────────────────────────────────────────────
SECTOR_SIZE       = 512          # bytes per sector
SECTORS_PER_CLUSTER = 8          # cluster = 4 KiB
CLUSTER_SIZE      = SECTOR_SIZE * SECTORS_PER_CLUSTER   # 4096 bytes
TOTAL_CLUSTERS    = 512          # gives ~2 MiB virtual disk
DISK_SIZE         = TOTAL_CLUSTERS * CLUSTER_SIZE

# FAT32 directory entry is 32 bytes
DIR_ENTRY_SIZE    = 32
DELETED_MARKER    = 0xE5         # FAT convention: 0xE5 in first byte = deleted

# Magic file signatures (carving anchors)
FILE_SIGNATURES: Dict[str, Tuple[bytes, bytes]] = {
    ".txt":  (b"TXT:",         b"<<EOF>>"),
    ".jpg":  (b"\xff\xd8\xff", b"\xff\xd9"),
    ".png":  (b"\x89PNG\r\n",  b"IEND\xaeB`\x82"),
    ".pdf":  (b"%PDF-",        b"%%EOF"),
    ".docx": (b"PK\x03\x04",   b"PK\x05\x06"),
}

RECOVERY_DIR = "recovered_files"
IMAGE_PATH   = "virtual_disk.img"


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()

def pad_cluster(data: bytes) -> bytes:
    """Pad data to the next cluster boundary."""
    remainder = len(data) % CLUSTER_SIZE
    if remainder:
        data += b"\x00" * (CLUSTER_SIZE - remainder)
    return data

def random_text(n_words: int = 40) -> bytes:
    words = ["recovery", "forensics", "sector", "cluster", "FAT32", "NTFS",
             "inode", "journal", "carving", "signature", "deleted", "entry",
             "metadata", "disk", "image", "testdisk", "recuva", "photorec"]
    body = " ".join(random.choices(words, k=n_words))
    return f"TXT:{body}<<EOF>>".encode()

def fake_jpg(size: int = 200) -> bytes:
    payload = bytes(random.getrandbits(8) for _ in range(size))
    return b"\xff\xd8\xff" + payload + b"\xff\xd9"

def fake_png(size: int = 150) -> bytes:
    payload = bytes(random.getrandbits(8) for _ in range(size))
    return b"\x89PNG\r\n" + payload + b"IEND\xaeB`\x82"

def fake_pdf(size: int = 180) -> bytes:
    payload = bytes(random.getrandbits(8) for _ in range(size))
    return b"%PDF-1.4 " + payload + b"%%EOF"

def fake_docx(size: int = 160) -> bytes:
    payload = bytes(random.getrandbits(8) for _ in range(size))
    return b"PK\x03\x04" + payload + b"PK\x05\x06"


# ─────────────────────────────────────────────
#  DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class DirEntry:
    """Simulated 32-byte FAT directory entry."""
    name: str          # 8.3 style
    ext:  str
    start_cluster: int
    size: int
    deleted: bool = False

    def encode(self) -> bytes:
        """Serialise to 32 bytes."""
        first = DELETED_MARKER if self.deleted else ord(self.name[0])
        name_bytes = (self.name.ljust(8)[:8]).encode("ascii")
        ext_bytes  = (self.ext.ljust(3)[:3]).encode("ascii")
        buf = bytearray(32)
        buf[0]    = first
        buf[1:8]  = name_bytes[1:]
        buf[8:11] = ext_bytes
        struct.pack_into("<I", buf, 20, self.start_cluster >> 16)
        struct.pack_into("<I", buf, 26, self.start_cluster & 0xFFFF)
        struct.pack_into("<I", buf, 28, self.size)
        return bytes(buf)

    @staticmethod
    def decode(raw: bytes, entry_idx: int) -> Optional["DirEntry"]:
        if len(raw) < 32:
            return None
        first = raw[0]
        if first == 0x00:
            return None                  # never used
        deleted = (first == DELETED_MARKER)
        name_bytes = bytes([first if not deleted else ord("?")]) + raw[1:8]
        name = name_bytes.decode("ascii", errors="replace").rstrip()
        ext  = raw[8:11].decode("ascii", errors="replace").rstrip()
        hi   = struct.unpack_from("<I", raw, 20)[0]
        lo   = struct.unpack_from("<H", raw, 26)[0]
        start = (hi << 16) | lo
        size  = struct.unpack_from("<I", raw, 28)[0]
        return DirEntry(name=name, ext=ext, start_cluster=start,
                        size=size, deleted=deleted)


@dataclass
class VirtualDisk:
    """
    Layout
    ------
    Offset 0                   : Directory Region  (first CLUSTER_SIZE bytes)
    Offset CLUSTER_SIZE        : Data Region       (remaining clusters)
    """
    image: bytearray = field(default_factory=lambda: bytearray(DISK_SIZE))
    next_cluster: int = 2          # clusters 0-1 reserved

    # --- Directory helpers ---
    def _dir_offset(self, slot: int) -> int:
        return slot * DIR_ENTRY_SIZE

    def write_dir_entry(self, slot: int, entry: DirEntry) -> None:
        off = self._dir_offset(slot)
        self.image[off:off + DIR_ENTRY_SIZE] = entry.encode()

    def read_dir_entry(self, slot: int) -> Optional[DirEntry]:
        off = self._dir_offset(slot)
        raw = bytes(self.image[off:off + DIR_ENTRY_SIZE])
        return DirEntry.decode(raw, slot)

    def max_dir_slots(self) -> int:
        return CLUSTER_SIZE // DIR_ENTRY_SIZE   # 128 entries in first cluster

    # --- Data region helpers ---
    def _data_offset(self, cluster: int) -> int:
        return CLUSTER_SIZE + (cluster - 2) * CLUSTER_SIZE

    def write_data(self, cluster: int, data: bytes) -> None:
        off = self._data_offset(cluster)
        padded = pad_cluster(data)
        self.image[off:off + len(padded)] = padded

    def read_data(self, cluster: int, size: int) -> bytes:
        off = self._data_offset(cluster)
        return bytes(self.image[off:off + size])

    # --- Allocate & write a file ---
    def add_file(self, name: str, ext: str, content: bytes,
                 slot: int) -> DirEntry:
        cluster = self.next_cluster
        self.next_cluster += max(1, (len(content) + CLUSTER_SIZE - 1) // CLUSTER_SIZE)
        self.write_data(cluster, content)
        entry = DirEntry(name=name, ext=ext,
                         start_cluster=cluster, size=len(content))
        self.write_dir_entry(slot, entry)
        return entry

    # --- "Delete" a file ---
    def delete_file(self, slot: int) -> DirEntry:
        entry = self.read_dir_entry(slot)
        if entry and not entry.deleted:
            entry.deleted = True
            self.write_dir_entry(slot, entry)
        return entry

    # --- Save / Load ---
    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.image)

    @staticmethod
    def load(path: str) -> "VirtualDisk":
        with open(path, "rb") as f:
            data = bytearray(f.read())
        vd = VirtualDisk(image=data)
        return vd

    # --- Raw bytes (for carving) ---
    def raw(self) -> bytes:
        return bytes(self.image)


# ─────────────────────────────────────────────
#  STEP 1  —  BUILD TEST ENVIRONMENT
# ─────────────────────────────────────────────

def build_test_environment() -> Tuple[VirtualDisk, Dict[str, dict]]:
    print("\n" + "="*62)
    print("  STEP 1: BUILDING VIRTUAL FAT32 DISK & WRITING TEST FILES")
    print("="*62)

    disk = VirtualDisk()
    files_written: Dict[str, dict] = {}

    test_files = [
        ("REPORT  ", "TXT", random_text(60)),
        ("PHOTO001", "JPG", fake_jpg(300)),
        ("LOGO    ", "PNG", fake_png(250)),
        ("CONTRACT", "PDF", fake_pdf(280)),
        ("PROPOSAL", "DOC", fake_docx(260)),
        ("NOTES   ", "TXT", random_text(80)),
        ("BACKUP  ", "JPG", fake_jpg(220)),
        ("INVOICE ", "PDF", fake_pdf(190)),
    ]

    for slot, (name, ext, content) in enumerate(test_files):
        entry = disk.add_file(name.strip(), ext, content, slot)
        files_written[f"{name.strip()}.{ext}"] = {
            "slot":    slot,
            "cluster": entry.start_cluster,
            "size":    entry.size,
            "md5":     md5(content),
            "content": content,
        }
        print(f"  [+] Written  {name.strip():8s}.{ext}  "
              f"cluster={entry.start_cluster}  size={entry.size:5d}B  "
              f"md5={md5(content)[:10]}…")

    disk.save(IMAGE_PATH)
    print(f"\n  Disk image saved → {IMAGE_PATH}  ({DISK_SIZE/1024:.0f} KiB)")
    return disk, files_written


# ─────────────────────────────────────────────
#  STEP 2  —  SIMULATE ACCIDENTAL DELETION
# ─────────────────────────────────────────────

def simulate_deletion(disk: VirtualDisk,
                      files_info: Dict[str, dict]) -> List[str]:
    print("\n" + "="*62)
    print("  STEP 2: SIMULATING ACCIDENTAL FILE DELETION")
    print("="*62)

    all_keys = list(files_info.keys())
    # Delete ~60% of files
    to_delete = random.sample(all_keys, k=int(len(all_keys) * 0.625))

    deleted_names = []
    for fname in to_delete:
        slot = files_info[fname]["slot"]
        disk.delete_file(slot)
        deleted_names.append(fname)
        print(f"  [✗] Deleted  {fname}")

    disk.save(IMAGE_PATH)
    print(f"\n  {len(deleted_names)} of {len(all_keys)} files deleted.")
    print("  NOTE: Data clusters are NOT zeroed — recovery is possible.")
    return deleted_names


# ─────────────────────────────────────────────
#  STEP 3a — RECOVERY PASS A: DIR ENTRY SCAN
#            (Recuva-style)
# ─────────────────────────────────────────────

def recover_by_dir_entry(disk: VirtualDisk) -> List[dict]:
    """
    Scan the directory region for entries where the first byte == 0xE5.
    Reconstruct filename (first char is lost → placeholder '?').
    Read data from the original cluster (still intact).
    """
    print("\n" + "="*62)
    print("  STEP 3a: RECOVERY PASS A — Directory Entry Scan (Recuva-style)")
    print("="*62)
    print("  Scanning directory region for 0xE5-marked entries…\n")

    recovered = []
    for slot in range(disk.max_dir_slots()):
        entry = disk.read_dir_entry(slot)
        if entry is None:
            break
        if entry.deleted and entry.size > 0 and entry.start_cluster >= 2:
            data = disk.read_data(entry.start_cluster, entry.size)
            status = "INTACT" if any(data) else "OVERWRITTEN"
            recovered.append({
                "slot":    slot,
                "name":    f"?{entry.name[1:]}",
                "ext":     entry.ext,
                "cluster": entry.start_cluster,
                "size":    entry.size,
                "data":    data,
                "method":  "DirEntry",
                "status":  status,
            })
            print(f"  [FOUND] slot={slot:3d}  ?{entry.name[1:]:7s}.{entry.ext}"
                  f"  cluster={entry.start_cluster:3d}  size={entry.size:5d}B"
                  f"  [{status}]")

    print(f"\n  Pass A recovered {len(recovered)} file(s).")
    return recovered


# ─────────────────────────────────────────────
#  STEP 3b — RECOVERY PASS B: FILE CARVING
#            (TestDisk / PhotoRec-style)
# ─────────────────────────────────────────────

def recover_by_carving(disk: VirtualDisk) -> List[dict]:
    """
    Scan every byte of the disk image looking for known file-type signatures.
    When a header is found, scan forward for the matching footer.
    """
    print("\n" + "="*62)
    print("  STEP 3b: RECOVERY PASS B — File Signature Carving (TestDisk-style)")
    print("="*62)
    print("  Scanning raw disk bytes for file-type magic numbers…\n")

    raw  = disk.raw()
    size = len(raw)
    carved: List[dict] = []

    for ext, (header, footer) in FILE_SIGNATURES.items():
        pos = 0
        file_num = 0
        while pos < size:
            idx = raw.find(header, pos)
            if idx == -1:
                break
            # Find footer
            end_idx = raw.find(footer, idx + len(header))
            if end_idx == -1:
                pos = idx + 1
                continue
            end_idx += len(footer)
            chunk = raw[idx:end_idx]
            file_num += 1
            carved.append({
                "name":    f"CARVED_{len(carved):03d}",
                "ext":     ext.lstrip("."),
                "offset":  idx,
                "size":    len(chunk),
                "data":    chunk,
                "method":  "Carving",
                "status":  "INTACT",
            })
            print(f"  [CARVED] offset=0x{idx:06X}  ext={ext:5s}"
                  f"  size={len(chunk):5d}B")
            pos = end_idx

    print(f"\n  Pass B carved {len(carved)} file(s).")
    return carved


# ─────────────────────────────────────────────
#  STEP 4  —  SAVE RECOVERED FILES
# ─────────────────────────────────────────────

def save_recovered_files(pass_a: List[dict],
                         pass_b: List[dict]) -> None:
    print("\n" + "="*62)
    print("  STEP 4: SAVING RECOVERED FILES TO DISK")
    print("="*62)

    if os.path.exists(RECOVERY_DIR):
        shutil.rmtree(RECOVERY_DIR)
    os.makedirs(os.path.join(RECOVERY_DIR, "pass_a_dir_entry"))
    os.makedirs(os.path.join(RECOVERY_DIR, "pass_b_carving"))

    for rec in pass_a:
        fname = f"{rec['name']}.{rec['ext']}".replace("?", "UNKNOWN_")
        path  = os.path.join(RECOVERY_DIR, "pass_a_dir_entry", fname)
        with open(path, "wb") as f:
            f.write(rec["data"])
        print(f"  [SAVED-A] {path}")

    for rec in pass_b:
        fname = f"{rec['name']}.{rec['ext']}"
        path  = os.path.join(RECOVERY_DIR, "pass_b_carving", fname)
        with open(path, "wb") as f:
            f.write(rec["data"])
        print(f"  [SAVED-B] {path}")


# ─────────────────────────────────────────────
#  STEP 5  —  VERIFICATION  (MD5 comparison)
# ─────────────────────────────────────────────

def verify_recovery(files_info: Dict[str, dict],
                    deleted_names: List[str],
                    pass_a: List[dict],
                    pass_b: List[dict]) -> None:
    print("\n" + "="*62)
    print("  STEP 5: VERIFICATION — MD5 HASH COMPARISON")
    print("="*62)

    verified = 0
    total    = len(deleted_names)

    # Build lookup: cluster → original md5
    cluster_to_md5 = {v["cluster"]: v["md5"] for v in files_info.values()}
    cluster_to_name = {v["cluster"]: k for k, v in files_info.items()}

    print("\n  Pass A — Directory Entry Recovery:")
    print(f"  {'File':25s}  {'Expected MD5':12s}  {'Recovered MD5':12s}  {'Match':5s}")
    print("  " + "-"*65)
    for rec in pass_a:
        c   = rec["cluster"]
        exp = cluster_to_md5.get(c, "unknown     ")
        got = md5(rec["data"])
        match = "✓ YES" if exp == got else "✗ NO"
        orig  = cluster_to_name.get(c, "???")
        if exp == got:
            verified += 1
        print(f"  {orig:25s}  {exp[:12]:12s}  {got[:12]:12s}  {match}")

    print("\n  Pass B — File Carving:")
    print(f"  {'Carved File':20s}  {'Offset':10s}  {'Size':8s}  {'Content Valid':13s}")
    print("  " + "-"*57)
    for rec in pass_b:
        ext    = "." + rec["ext"]
        header = FILE_SIGNATURES.get(ext, (b"", b""))[0]
        footer = FILE_SIGNATURES.get(ext, (b"", b""))[1]
        valid  = rec["data"].startswith(header) and rec["data"].endswith(footer)
        flag   = "✓ VALID" if valid else "✗ CORRUPT"
        print(f"  {rec['name']+'.'+rec['ext']:20s}  "
              f"0x{rec['offset']:06X}    "
              f"{rec['size']:6d}B  {flag}")


# ─────────────────────────────────────────────
#  STEP 6  —  FINAL REPORT
# ─────────────────────────────────────────────

def print_final_report(files_info: Dict[str, dict],
                       deleted_names: List[str],
                       pass_a: List[dict],
                       pass_b: List[dict]) -> None:
    total_files   = len(files_info)
    total_deleted = len(deleted_names)
    pass_a_found  = len(pass_a)
    pass_b_found  = len(pass_b)
    unique_carved = len(set(r["offset"] for r in pass_b))

    print("\n" + "="*62)
    print("  FINAL RECOVERY REPORT")
    print("="*62)
    print(f"""
  ┌─────────────────────────────────────────────┐
  │  Virtual Disk Image  : {IMAGE_PATH:<21s}│
  │  Disk Size           : {DISK_SIZE//1024:<5d} KiB               │
  │  Cluster Size        : {CLUSTER_SIZE:<5d} bytes              │
  │  File System Type    : FAT32 (simulated)    │
  ├─────────────────────────────────────────────┤
  │  Files Written       : {total_files:<4d}                     │
  │  Files Deleted       : {total_deleted:<4d}                     │
  ├─────────────────────────────────────────────┤
  │  PASS A (Dir Entry)  : {pass_a_found:<4d} file(s) found      │
  │  PASS B (Carving)    : {unique_carved:<4d} unique offset(s)   │
  ├─────────────────────────────────────────────┤
  │  Recovery Folder     : ./{RECOVERY_DIR:<23s}│
  └─────────────────────────────────────────────┘

  KEY OBSERVATIONS
  ────────────────
  • FAT32 deletion only marks entry bytes as 0xE5 — it does NOT
    zero out the data clusters. This is why recovery is possible.

  • NTFS behavior is similar: the MFT entry is marked free but
    the $DATA attribute and cluster runs persist until reused.

  • Recuva (Pass A) is fast but relies on directory metadata
    surviving. Once overwritten, filenames are partially lost
    (first character gone, shown as '?').

  • TestDisk / PhotoRec (Pass B) ignores metadata entirely and
    scans raw bytes for known file headers/footers, making it
    effective even when the directory region is corrupted.

  • NTFS-specific tools (like NTFSUndelete, Autopsy) also
    leverage the journal ($LogFile / $UsnJrnl) to reconstruct
    file paths — not simulated here but the principle is the same.

  REAL-WORLD RECOVERY TIPS
  ─────────────────────────
  1. Stop writing to the disk immediately after deletion.
  2. Work on a byte-for-byte clone (dd, FTK Imager) — never the original.
  3. Use Recuva for quick Windows FAT/NTFS recovery.
  4. Use TestDisk for partition table & MFT repair.
  5. Use PhotoRec for deep carving when metadata is gone.
  6. For SSDs: TRIM may have already zeroed freed clusters — act fast.
""")
    print("  Recovery simulation complete.\n")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║   TASK 3 — LOST DATA RECOVERY SIMULATION                ║")
    print("║   Safe test environment | FAT32 virtual disk image      ║")
    print("╚══════════════════════════════════════════════════════════╝")

    random.seed(42)

    # 1. Build environment
    disk, files_info = build_test_environment()

    # 2. Delete files
    deleted_names = simulate_deletion(disk, files_info)

    # 3. Reload disk (simulating fresh tool session)
    disk = VirtualDisk.load(IMAGE_PATH)

    # 4. Recovery passes
    pass_a = recover_by_dir_entry(disk)
    pass_b = recover_by_carving(disk)

    # 5. Save recovered files
    save_recovered_files(pass_a, pass_b)

    # 6. Verify
    verify_recovery(files_info, deleted_names, pass_a, pass_b)

    # 7. Report
    print_final_report(files_info, deleted_names, pass_a, pass_b)

    # Cleanup disk image
    if os.path.exists(IMAGE_PATH):
        os.remove(IMAGE_PATH)


if __name__ == "__main__":
    main()
