"""python3 table.py ROWS.jsonl[.gz] ... : the rows of check.py as a table."""
import gzip
import json
import sys
from statistics import mean, median


def load(paths):
    return [json.loads(line) for p in paths for line in (gzip.open(p, 'rt') if p.endswith('.gz') else open(p))]


def pct(x):
    return '%5.1f%%' % (100 * x)


def bytes_read(r, column):
    """Bytes read with 8-bit keys, over the bytes of reading every key and value in 16 bits. Worked out, not measured. Counted:
    the tokens that are always read, the pages that are not skipped, and for every old token the 8-bit copy of its key. Each page
    also has a lowest value and a step per dimension, two centres for its values (all 16 bits) and four single numbers."""
    B, far = r['page'], r['pages'] * r['page']
    copy = 1 / 4 + (2 + 1 / 32) / B  # of a token's 512 bytes: 128 numbers of 16 bits for its key, as many for its value
    return (r['tokens'] - far + r[column] * B + far * copy) / r['tokens']


def main(paths):
    rows = load(paths)
    key = lambda r: (r['kind'], r['model'], r['tokens'], r['text'], r['page'], r.get('bits') or 0, r.get('guess') or '')
    for k in sorted({key(r) for r in rows}):
        g = [r for r in rows if key(r) == k]
        share = lambda f, of=g: pct(sum(map(f, of)) / len(of))
        kind, model, tokens, text, size, bits, guess = k
        print('\n%s | %s, %d tokens of %s | %d %s' % (kind, model, tokens, text, len(g), 'draws' if kind == 'sample' else 'cases'), end=' | ')
        if kind == 'storage':
            print('%d bits, pages of %d\n  real error: median %s, over 10%% in %s | 10%% could be promised in %s (%s if the score errors were known exactly)' % (
                bits, size, pct(median(r['error'] for r in g)), share(lambda r: r['error'] > .1), share(lambda r: r['room'] <= .1),
                share(lambda r: r['room_best'] <= .1)))
        elif kind == 'sample':
            far = g[0]['far']
            print('by %s | far tokens read, of %d (the other %d are always read)' % (guess, far, tokens - far))
            hard = [r for r in g if r['error_if_unread'] > .1]
            for name, of in (('all', g), ('where far tokens are needed', hard), ('of those, not read in full', [r for r in hard if r['read'] < r['far']])):
                if of:
                    print('  %-28s %5d | median %.0f, mean %.0f (%s) | in full %s | over 10%% wrong %s' % (
                        name, len(of), median(r['read'] for r in of), mean(r['read'] for r in of),
                        pct(mean(r['read'] / r['far'] for r in of)), share(lambda r: r['read'] == r['far'], of), share(lambda r: r['error'] > .1, of)))
        else:
            print('%d pages of %d' % (g[0]['pages'], size))
            for c in [c for c in g[0] if c == 'best first, true error known' or ': ' in c]:
                s = [r[c] / r['pages'] for r in g]
                print('  %-62s read: median %s, mean %s | under half %s' % (c, pct(median(s)), pct(mean(s)), share(lambda r: r[c] <= .5 * r['pages'])))
                if kind in ('shared', 'layer') and c.startswith('8-bit keys'):
                    by = [bytes_read(r, c) for r in g]
                    print('  %-62s bytes: median %s, mean %s | more than plain attention %s' % (
                        '  against plain attention', pct(median(by)), pct(mean(by)), pct(mean(x > 1 for x in by))))


if __name__ == '__main__':
    main(sys.argv[1:])
