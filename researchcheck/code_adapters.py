"""ResearchCheck-authored small probes; execute only inside the container."""
import json
import math
import os
from pathlib import Path
import sys


def bm25s_mini():
    import bm25s
    # Deliberately tiny original material, not copied paper benchmark data.
    corpus = ['archival memory preserves project preferences',
              'retrieval scoring selects evidence passages',
              'astronomy studies distant planetary systems']
    tokens = bm25s.tokenize(corpus, stopwords='en')
    retriever = bm25s.BM25()
    retriever.index(tokens)
    query = bm25s.tokenize(['archival memory preferences'], stopwords='en')
    ids, scores = retriever.retrieve(query, k=2)
    indexes = [[int(i) for i in row] for row in ids]
    values = [[float(s) for s in row] for row in scores]
    if any(not math.isfinite(s) for row in values for s in row):
        raise ValueError('nonfinite scores')
    result = {'adapter': 'bm25s_mini', 'corpus_size': 3, 'query_count': 1,
              'retrieved_ids': indexes, 'scores': values,
              'scope': 'synthetic API smoke only; no paper performance claim'}
    (Path(os.environ['RESEARCHCHECK_OUTPUT']) / 'result.json').write_text(json.dumps(result))
    print('BM25S indexing and retrieval probe completed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['bm25s_mini']:
        bm25s_mini()
    else:
        raise SystemExit('unsupported adapter')
