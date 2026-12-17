#!/usr/bin/env python3
"""Futoshiki Blitz -- batch solver entrypoint.

I/O contract
------------
The grader runs this file as ``python3 -P -s main.py`` on Python 3.13, with
the standard library only, no network, one CPU and 1024 MB.  ``-P`` keeps the
repository directory off ``sys.path`` and the working directory is never the
repository, so this file imports nothing of its own and opens no file by a
relative path.

Each run handles one test batch.  The batch directory is read from the
environment -- the local rig exports MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
a container sets them to /input and /output, and MF_IN / MF_OUT are accepted
aliases -- falling back to /input and /output.  Every ``*.in`` file in the
input directory is read in sorted(os.listdir()) order and written to
``<same basename>.out`` in the output directory, so a pack holding more than
one batch can never be silently dropped.

The answer file is whitespace-separated plain integers and nothing else: for
each puzzle in the input's order, N lines of N numbers.  The comparison is
number by number, so every value goes out through str() of an int -- a
leading zero, a plus sign or a decimal point would fail the test.

Determinism
-----------
Each test is run twice and both runs must write identical bytes.  Nothing
here reads the clock, draws random numbers, or iterates a set or a dict whose
order could vary: branch cells are chosen by lowest cell index and their
values are tried in ascending order, so the same input always produces the
same bytes.  Standard output stays unused; the grader never reads it.

Solver shape
------------
One int bitmask per cell (bit ``v-1`` set means value ``v`` is still
possible), a work list of the cells whose domain shrank, inequality bounds
trimmed from both ends, a flat undo trail instead of a copy of the mask list
per search node, and branching on the fewest candidates.
"""

import os

# Per-N tables, built once and reused: peers[cell] and the adjacency lists
# that hold the inequalities.  The adjacency lists are emptied per puzzle
# because the inequalities differ from puzzle to puzzle.
_LAYOUT = {}


def _layout(n):
    """Return (peers, adj) for an n*n grid.

    peers[cell] lists the other cells of the same row and the other cells of
    the same column, which is the all-different rule's whole reach.
    adj[cell] holds the (small, large) inequality pairs touching that cell.
    """
    cached = _LAYOUT.get(n)
    if cached is not None:
        return cached
    size = n * n
    peers = []
    for cell in range(size):
        r, c = divmod(cell, n)
        base = r * n
        near = [base + k for k in range(n) if k != c]
        near += [k * n + c for k in range(n) if k != r]
        peers.append(near)
    adj = [[] for _ in range(size)]
    _LAYOUT[n] = (peers, adj)
    return peers, adj


def _solve(n, givens, pairs):
    """Return one puzzle's solution as a flat row-major list of ints."""
    size = n * n
    full = (1 << n) - 1
    peers, adj = _layout(n)
    for lst in adj:
        lst.clear()
    for a, b in pairs:
        # The pair is (smaller-value cell, larger-value cell), exactly as the
        # input states it.  The SAME pair is stored at both endpoints; putting
        # (b, a) in b's own list would read the inequality backwards and make
        # every puzzle unsolvable.
        adj[a].append((a, b))
        adj[b].append((a, b))

    masks = [full] * size
    for cell, v in givens:
        masks[cell] = 1 << (v - 1)

    trail = []  # flat: [cell, old_mask, cell, old_mask, ...]

    def dive(queue):
        """Propagate the work list, then branch on the tightest cell.

        The four hot tables are re-bound to plain locals at every entry: a
        closure read is LOAD_DEREF, a local read is LOAD_FAST, and the mask
        list is touched a dozen times or more per propagated cell.  The four
        assignments per node cost less than the derefs they save, and the
        lists themselves are never re-bound, only mutated in place.
        """
        ms = masks
        tl = trail
        pz = peers
        ad = adj
        fl = full
        sz = size

        while queue:
            c = queue.pop()
            while True:
                mc = ms[c]

                # rule: a cell with no candidate value left is a contradiction
                if not mc:
                    return False

                # rule: all-different.  A cell reduced to a single value takes
                # that value out of every other cell of its row and column,
                # and any peer that empties fails this branch.
                if not mc & (mc - 1):
                    for p in pz[c]:
                        mp = ms[p]
                        if mp & mc:
                            nm = mp ^ mc
                            if not nm:
                                return False
                            ms[p] = nm
                            tl.append(p)
                            tl.append(mp)
                            queue.append(p)

                # rule: inequality a < b, trimmed from both ends.
                #   * a keeps only values strictly below b's largest possible
                #     value: hi = mb.bit_length(), so mask off bits >= hi.
                #   * b keeps only values strictly above a's smallest possible
                #     value: lo = index of a's low bit, so mask off bits < lo.
                # A trim that empties either side fails the branch.
                for a, b in ad[c]:
                    ma = ms[a]
                    mb = ms[b]
                    hi = mb.bit_length()
                    na = ma & ((1 << (hi - 1)) - 1)
                    if na != ma:
                        if not na:
                            return False
                        ms[a] = na
                        tl.append(a)
                        tl.append(ma)
                        queue.append(a)
                    lo = (na & -na).bit_length()
                    nb = mb & (fl ^ ((1 << lo) - 1))
                    if nb != mb:
                        if not nb:
                            return False
                        ms[b] = nb
                        tl.append(b)
                        tl.append(mb)
                        queue.append(b)

                # c can be trimmed as the far end of one of its own pairs, so
                # loop again until its mask is stable and every rule has seen
                # the final value set.
                if ms[c] == mc:
                    break

        # rule: fewest candidates first.  Take the smallest domain that is not
        # yet a singleton, stopping at 2 because nothing smaller can branch.
        pick = -1
        fewest = n + 1
        for i in range(sz):
            m = ms[i]
            if m & (m - 1):
                cnt = m.bit_count()
                if cnt < fewest:
                    fewest = cnt
                    pick = i
                    if cnt == 2:
                        break
        if pick < 0:
            return True  # every cell is a singleton: the grid is solved

        rest = ms[pick]
        while rest:
            bit = rest & -rest
            rest ^= bit
            mark = len(tl)
            tl.append(pick)
            tl.append(ms[pick])
            ms[pick] = bit
            if dive([pick]):
                return True
            # undo every change this branch made, back to the mark, without
            # any per-node copy of the mask list
            while len(tl) > mark:
                old = tl.pop()
                ms[tl.pop()] = old
        return False

    if not dive(list(range(size))):
        return None
    return [masks[i].bit_length() for i in range(size)]


def _dir_from_env(primary, alias, fallback):
    """Resolve one batch directory: MAKEFUN_* then the MF_* alias then the
    house path.

    Outside a container the local rig sets MAKEFUN_INPUT_DIR and
    MAKEFUN_OUTPUT_DIR to real directories on this machine; inside a container
    the same variables name /input and /output.  MF_IN / MF_OUT are accepted
    aliases, and the /input and /output fallbacks are used only when neither
    variable is set, so the house path is never opened unconditionally.
    An empty value counts as unset.
    """
    for var in (primary, alias):
        value = os.environ.get(var)
        if value:
            return value
    return fallback


def _main():
    indir = _dir_from_env("MAKEFUN_INPUT_DIR", "MF_IN", "/input")
    outdir = _dir_from_env("MAKEFUN_OUTPUT_DIR", "MF_OUT", "/output")
    os.makedirs(outdir, exist_ok=True)

    # Results go to files only: standard output must stay unused.  The grader
    # never reads it, and every test is run twice with a byte-for-byte
    # comparison, so anything printed is at best wasted work.  A real error
    # still reaches stderr, which costs nothing when the run is correct.
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(indir, name), "rb") as fh:
            nums = list(map(int, fh.read().split()))

        lines = []
        total = nums[0]
        i = 1
        for _ in range(total):
            n = nums[i]
            k = nums[i + 1]
            i += 2

            givens = []
            for cell in range(n * n):
                v = nums[i]
                i += 1
                if v:
                    givens.append((cell, v))

            pairs = []
            for _ in range(k):
                r1 = nums[i]
                c1 = nums[i + 1]
                r2 = nums[i + 2]
                c2 = nums[i + 3]
                i += 4
                # (smaller-value cell, larger-value cell) as the input states
                pairs.append((r1 * n + c1, r2 * n + c2))

            grid = _solve(n, givens, pairs)
            for r in range(n):
                lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))

        with open(os.path.join(outdir, name[:-3] + ".out"), "wb") as fh:
            fh.write(("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    _main()
