# Hash-quality check for Engram's splitmix64_bit_slice on structured 3x3+square keys.
import numpy as np, math, itertools
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
def mix(x):
    with np.errstate(over='ignore'):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))
# reference check vs Swift: first output of SplitMix64 seeded 0 = 0xE220A8397B1DCDAF
assert int(mix(np.array([0],dtype=np.uint64))[0]) == 0xE220A8397B1DCDAF

rng = np.random.default_rng(1)
def patch_keys(n):
    # skewed per-cell code distribution like chess: lots of empty, pawns, off-board at edges
    sq = rng.integers(0, 64, n); r, f = sq // 8, sq % 8
    probs = np.array([0.55,0.08,0.02,0.02,0.02,0.01,0.01,0.08,0.02,0.02,0.02,0.01,0.01]); probs /= probs.sum()
    key = np.zeros(n, dtype=np.uint64)
    for i,(dr,df) in enumerate(itertools.product((-1,0,1),(-1,0,1))):
        code = rng.choice(13, n, p=probs).astype(np.uint64)
        off = ((r+dr)<0)|((r+dr)>7)|((f+df)<0)|((f+df)>7)
        code[off] = 13
        key += code * np.uint64(14**i)
    return np.unique(key | (sq.astype(np.uint64) << np.uint64(35)))
def sparse_keys():
    # exhaustive low-complexity set: every square, every patch with <= 2 non-empty in-board cells
    out=[]
    for sq in range(64):
        r,f=divmod(sq,8); base=0; cells=[]
        for i,(dr,df) in enumerate(itertools.product((-1,0,1),(-1,0,1))):
            if 0<=r+dr<=7 and 0<=f+df<=7: cells.append(i)
            else: base += 13*14**i
        out.append(base|(sq<<35))
        for i in cells:
            for c in range(1,13): out.append((base+c*14**i)|(sq<<35))
        for i,j in itertools.combinations(cells,2):
            for c in range(1,13):
                for d in range(1,13): out.append((base+c*14**i+d*14**j)|(sq<<35))
    return np.unique(np.array(out,dtype=np.uint64))

def report(name, keys, wordseed):
    n=len(keys); M=2**20
    w = mix(keys ^ np.uint64(wordseed))
    heads=[((w >> np.uint64(20*h)) & np.uint64(M-1)).astype(np.int64) for h in range(3)]
    print(f"== {name}: {n:,} distinct keys, word seed {wordseed:#x}")
    e_distinct = M*(1-math.exp(-n/M)); sd = math.sqrt(M*math.exp(-n/M)*(1-(1+n/M)*math.exp(-n/M)))
    for h,ix in enumerate(heads):
        cnt=np.bincount(ix,minlength=M); dist=(cnt>0).sum()
        chi=((cnt-n/M)**2/(n/M)).sum(); z_chi=(chi-(M-1))/math.sqrt(2*(M-1))
        print(f"  head {h} bits {20*h}-{20*h+19}: distinct rows {dist:,} (ideal {e_distinct:,.0f}, {(dist-e_distinct)/sd:+.2f} sd)  chi-square z {z_chi:+.2f}  max load {cnt.max()}")
    bits=np.array([((w>>np.uint64(b))&np.uint64(1)).mean() for b in range(60)])
    zb=(bits-0.5)/math.sqrt(0.25/n)
    print(f"  per-bit bias, bits 0-59: worst |z| {np.abs(zb).max():.2f} (bit {int(np.abs(zb).argmax())}); |z|>3: {(np.abs(zb)>3).sum()}")
    for a,b in ((0,1),(0,2),(1,2)):
        joint = heads[a]*M+heads[b]; pairs_joint = n-len(np.unique(joint))
        expected = n*n/2/(M*M)
        print(f"  heads {a}&{b}: keys colliding in both {pairs_joint} (ideal ~{expected:.1f})")
for ws in (0x0, 0x5DEECE66D1234567, 0xD1B54A32D192ED03):
    report("chess-like random patches", patch_keys(6_000_000), ws)
report("exhaustive sparse patches (<=2 pieces)", sparse_keys(), 0x5DEECE66D1234567)
