"""Random numbers for the things (docs/ITEMS.md): the same key gives the same number."""
import zlib


def rnd(*key) -> float:
    """0..1. streets_base.rnd is the checksum itself, and checksums of keys that end alike differ by a fixed pattern: what one draw had chosen, the next one knew ("pick" a paving stamp, then "look": always
    the same five of fourteen; tall hedges came in one look of six). So here it is stirred once more."""
    x = zlib.crc32(repr(key).encode())
    x = (x ^ x >> 16) * 0x45D9F3B & 0xFFFFFFFF
    x = (x ^ x >> 16) * 0x45D9F3B & 0xFFFFFFFF
    return (x ^ x >> 16) / 4294967296
