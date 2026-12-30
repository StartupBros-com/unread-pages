# Unread pages

Can an attention head skip most of a long context and still *prove* its answer is within 10%?

[This page of maths](https://x.com/cloudseedingtec/status/2138190416038265225) by @cloudseedingtec gives an exact condition for it. Split the KV cache into pages. For each page you skip, keep a small summary: a box around its keys, a norm for the fast rotary dimensions, a ball around its values. The condition says when the answer you return is within 10% of every answer those summaries allow.

Several independent AI reviewers went through the page's boxed results for us, and tried the attention bounds and the condition on random small cases. None of them found a wrong one. This repo asks the next question: on a real model, how many pages can you skip before the condition fails?

As written, the exact condition is a maximum over 2^(pages + 1) sign choices, too many for thousands of pages, so we close in on it from both sides: a cheaper test that only says yes when it is safe, and a search for a counterexample. The two land within a point or two of each other for these summaries.

## Result

Qwen2.5-7B-Instruct, 131,072 tokens, two documents. Share of the old pages a typical (median) head has to read, first document / second document:

| | Pages of 8 tokens | Pages of 64 tokens |
|---|---:|---:|
| Really needed: best pages first, true error known | 0.4% / 0.2% | 1.1% / 0.6% |
| **With the page summaries, any test in our page order** | **94% / 91%** | **100% / 100%** |
| With an 8-bit copy of every key ([below](#8-bit-keys)), by the cheaper test | 4% / 3% | 11% / 6% |
| If you knew each page's exact highest and lowest score | 9% / 6% | 30% / 24% |
| If you knew each page's exact weight | 3% / 2% | 7% / 4% |

So for one head the condition is not the obstacle, the summaries are. The box and the norm bound are so loose that almost any skipped page could hold a very high score. The last two rows show how much room a tighter summary has, though both use the page's true scores. An 8-bit copy of every key does not, and by the same cheaper test it does about as well as exact page weights would (5% / 3% and 10% / 5%).

"Any test" means this: with fewer pages read, in our order, `bounds.py` finds two answers that both fit the summaries and are too far apart for any single answer to be within 10% of both. No cleverer test on the same pages and summaries can get around that. Another order might need fewer pages: ours is worked out from the true answer, but not proven best. The older, cheaper test (each skipped page takes a share of the slack) needs about the same: 95% / 93% with pages of 8.

Not every head is this hard. The mean is 78% / 77% with pages of 8, and about 18% of cases pass with under half the pages read, most of them in the first and last layers. For all 28 heads of a layer together, every case needed all the pages (40 cases per document, pages of 64), and tighter summaries would help less: 91% / 87% with exact highest and lowest scores, 61% / 55% with exact page weights.

## 8-bit keys

After we published the rows above, @cloudseedingtec pointed us to their [Project Lantern](https://github.com/cloudseedingtechnologies-ux/project-lantern), which fixes most of it. It keeps an 8-bit copy of every old token's key, reads all the copies for every query, and only then decides which pages to open. [Penumbra](https://arxiv.org/abs/2612.23910) had published the idea of bounding what you skip from a cheap copy of every key, with 4 bits and a guarantee on the attention weight instead of the answer.

We tried our own version of it (`from_eight_bits` in `check.py`) on the same model, documents and heads. The copy gives every score to within a small known error, which bounds each page's weight and its average value. Median share of the old pages read, first document / second document, by the cheaper test, which only says yes when it is safe:

| | Pages of 8 | Pages of 64 | Pages of 128 |
|---|---:|---:|---:|
| One head | 4% / 3% | 11% / 6% | 13% / 8% |
| The 7 heads that share the same keys and values, each picking its own pages | 23% / 21% | 38% / 31% | 43% / 32% |
| The same 7 heads, picking together | 22% / 21% | 35% / 29% | 41% / 32% |
| Bytes read for those 7, picking together, copies included, against plain attention | 72% / 71% | 64% / 58% | 68% / 59% |

For one head this works: it reads a small part of its old pages and can prove the 10%. But seven heads share each key and value here, and a page can only stay closed if all seven can do without it, so the group opens several times as many pages as one head. Picking together starts from what the seven picked alone and tries once to close blocks of pages, least needed first, keeping a block closed only if all seven still pass. It helps a little. We don't know the smallest set that would do.

The copies cost something too: reading them for every query is a quarter of plain attention's bytes before any page is opened, and they take memory on top of the full cache. Pages of 8 open the fewest tokens but need more bytes, because what is kept per page adds up. The bytes are worked out from the counts (`bytes_read` in `table.py`), not measured on a GPU, and they are for a reader that knew which pages to open: finding the set by closing pages again would mean having read them. In 3% to 21% of cases the group would read more than plain attention does, mostly in the first and last layers.

For all 28 heads of a layer together we only have the search for a counterexample. In a typical case, with pages of 64 in our page order, it still finds one until 63% / 57% of the pages are read. It knows each page's range of weights and one ball around its average value, so a test that gets more out of the copies might need fewer.

## Sampling instead

Drop the proof, and draw a few old tokens at random, with chances set by a cheap guess of their scores. Weigh them back by their true scores, and stop when twice the estimated standard error is under 10%. The guess comes from a 9-byte index entry per key.

| 131,072 tokens, by the 9-byte index | Old tokens read, of 129,976 | Over 10% wrong |
|---|---:|---:|
| All draws | median 585 / 381, mean 2,560 / 1,949 | 0.8% / 1.0% |
| Only where old tokens are needed | median 1,014 / 816, mean 3,247 / 2,573 | 1.1% / 1.3% |

This is an estimate with a measured error rate, not a guarantee, and some heads miss more often than others (over both documents, 7 of the 140 heads miss more than 5% of the time; the worst one misses 47% on the second document). The idea is not ours: [VerKV](https://arxiv.org/abs/2611.11319) and [vAttention](https://arxiv.org/abs/2510.05688) both do versions of it. The guess still scans every old token's 9 bytes. At 32,768 tokens it does worse: 13% of draws gave up and read everything.

## What to keep in mind

- One model, two documents (public NTSB accident reports, back to back), 5 of the 28 layers, all 28 heads, the last 8 tokens. That is 1,120 cases per document (160 for groups of 7 heads, 40 for whole layers), and they are not independent.
- The first 64 and the latest 1,024 tokens are always read, and are not in the counts.
- The method gets the benefit of the doubt: exact numbers instead of rounded ones, and a page order worked out from the true answer. That goes for the 8-bit keys and the bytes as well.
- Errors are per head (or per layer). We did not check whether the model's final answers change, and we measured no speed.
- [project-89/coherence-llm](https://github.com/project-89/coherence-llm), part of the same exchange, published a probe of these bounds a few hours before our runs, on Qwen2.5-1.5B at 4K and 16K tokens. With 8 pages of 32 opened, no layer passed 10% there either.

## Run it

```bash
pip install -r requirements.txt
python3 -m unittest                     # the bounds, on small cases: seconds
# about a minute without a GPU, after the model download
python3 check.py --model Qwen/Qwen2.5-0.5B-Instruct --text texts/a.txt --tokens 4096 --queries 2
python3 table.py rows.jsonl
```

The full run needs a 48 GB GPU:

```bash
python3 check.py --text texts/a.txt --tokens 131072 --page 8 --out a8.jsonl
python3 check.py --text texts/a.txt --tokens 131072 --page 64 --do pages,grouped,layer,storage,sample --out a64.jsonl
python3 check.py --text texts/a.txt --tokens 131072 --page 128 --do pages,layer --out a128.jsonl
python3 table.py a8.jsonl a64.jsonl a128.jsonl
```

`python3 table.py results/*.gz` prints the tables above from our saved rows. The remarks about single layers and heads come from the same rows, grouped by `layer` and `head`.

| File | |
|---|---|
| `bounds.py` | The tests: when is an answer safe, and the search for one that proves it is not |
| `check.py` | Runs a real model and counts the pages |
| `sketch.py` | The 9-byte index, from [our VerKV fork](https://github.com/StartupBros-com/verifiedKV/tree/coded-sketch/experiments/coded_sketch) |
| `results/` | Every row behind the tables, plus storage in 3 to 8 bits and pages grouped by similar keys |

**Have a tighter summary?** Add it to `score` in `pages()` in `check.py` as a lowest and highest score per page, minus `base` like the others, or to `weight` as a lowest and highest page weight. If the count drops, open a pull request and we'll add it to the table.

MIT licence. The reports are US government works.
