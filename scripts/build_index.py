import argparse
import json
import os
import pickle

from rag.corpus import Chunk, InMemoryCorpus
from rag.embedder import Embedder
from rag.index import build_index


def load_chunks(path: str):
    chunks = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            chunks.append(Chunk(chunk_id=obj['chunk_id'], text=obj['text'], meta=obj.get('meta', {})))
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--index-dir', required=True)
    parser.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    os.makedirs(args.index_dir, exist_ok=True)
    chunks = load_chunks(args.corpus)
    corpus = InMemoryCorpus(chunks)

    embedder = Embedder(model_name=args.embed_model, device=args.device)
    embeddings = embedder.encode([c.text for c in chunks])
    index = build_index(embeddings, [c.chunk_id for c in chunks])

    with open(os.path.join(args.index_dir, 'corpus.pkl'), 'wb') as f:
        pickle.dump(corpus, f)
    with open(os.path.join(args.index_dir, 'index.pkl'), 'wb') as f:
        pickle.dump(index, f)

    print(f'Built index for {len(chunks)} chunks at {args.index_dir}')

if __name__ == '__main__':
    main()
