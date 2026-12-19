import struct
import sys
from pathlib import Path


def parse_imports(p):
    d = Path(p).read_bytes()
    pe = struct.unpack_from('<I', d, 0x3C)[0]
    nsec = struct.unpack_from('<H', d, pe + 2)[0]
    size_opt = struct.unpack_from('<H', d, pe + 16)[0]
    opt = pe + 20
    magic = struct.unpack_from('<H', d, opt)[0]
    is64 = magic == 0x20B
    ddir_start = opt + (112 if is64 else 96)
    import_rva, _import_size = struct.unpack_from('<II', d, ddir_start + 8)
    if not import_rva:
        return []
    sec_off = opt + size_opt
    secs = []
    for i in range(nsec):
        vs, va, _rs, ro = struct.unpack_from('<IIII', d, sec_off + i * 40)
        secs.append((va, va + vs - 1, ro))

    def tooff(rva):
        for va0, va1, ro in secs:
            if va0 <= rva <= va1:
                return ro + (rva - va0)
        return None

    out = []
    off = tooff(import_rva)
    while off and off < len(d):
        _ts, _fwd, name_rva, desc_rva = struct.unpack_from('<IIII', d, off)
        if not name_rva and not desc_rva:
            break
        no = tooff(name_rva) if name_rva else None
        nm = d[no : d.index(b'\0', no)].decode(errors='replace') if no else '(thunk)'
        libs = []
        if desc_rva:
            fn_off = tooff(desc_rva)
            i = 0
            while fn_off is not None and i < 4000:
                ent = struct.unpack_from('<I', d, fn_off + i * 4)[0]
                if ent == 0:
                    break
                if ent & 0x80000000:
                    libs.append(f'ord#{ent & 0xFFFF}')
                else:
                    fo = tooff(ent)
                    if fo is None:
                        break
                    libs.append(d[fo : d.index(b'\0', fo)].decode(errors='replace'))
                i += 1
        out.append(f'{nm}: {", ".join(libs)}')
        off += 20
    return out


if __name__ == '__main__':
    for f in sys.argv[1:]:
        print(f'== {Path(f).name} ==')
        for line in parse_imports(f):
            print('  ', line)
        if not parse_imports(f):
            print('   (no import table / static)')
