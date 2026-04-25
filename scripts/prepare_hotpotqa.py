import argparse
import json
import os
from typing import Dict, List, Tuple


def chunk_sentences(sentences: List[str], chunk_size: int = 3, stride: int = 2) -> List[str]:
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    if stride <= 0:
        raise ValueError('stride must be positive')
    chunks = []
    for start in range(0, len(sentences), stride):
        window = sentences[start:start + chunk_size]
        if not window:
            break
        text = ' '.join(s.strip() for s in window if s and s.strip())
        if text:
            chunks.append(text)
        if start + chunk_size >= len(sentences):
            break
    return chunks


def load_hotpot_records(path: str) -> List[Dict]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict) and 'data' in data:
        return data['data']
    if isinstance(data, list):
        return data
    raise ValueError('Unsupported HotpotQA JSON format')


def build_corpus(records: List[Dict], chunk_size: int, stride: int) -> Tuple[List[Dict], Dict[str, List[str]]]:
    corpus = []
    title_to_chunk_ids: Dict[str, List[str]] = {}
    for ex in records:
        ex_id = ex.get('_id', 'unknown')
        context = ex.get('context', [])
        for title, sentences in context:
            page_chunks = chunk_sentences(sentences, chunk_size=chunk_size, stride=stride)
            for idx, chunk_text in enumerate(page_chunks):
                chunk_id = f'{ex_id}::{title}::{idx}'
                corpus.append({
                    'chunk_id': chunk_id,
                    'text': f'Title: {title}. {chunk_text}',
                    'meta': {
                        'example_id': ex_id,
                        'title': title,
                        'chunk_index': idx,
                    }
                })
                title_to_chunk_ids.setdefault(f'{ex_id}::{title}', []).append(chunk_id)
    return corpus, title_to_chunk_ids


def supporting_chunk_ids(example_id: str, title: str, sent_id: int, context_lookup: Dict[str, List[str]], chunk_size: int, stride: int) -> List[str]:
    key = f'{example_id}::{title}'
    ids = context_lookup.get(key, [])
    matched = []
    for chunk_id in ids:
        chunk_idx = int(chunk_id.rsplit('::', 1)[-1])
        start = chunk_idx * stride
        end = start + chunk_size - 1
        if start <= sent_id <= end:
            matched.append(chunk_id)
    return matched


def build_eval(records: List[Dict], context_lookup: Dict[str, List[str]], chunk_size: int, stride: int, limit: int = None) -> List[Dict]:
    eval_rows = []
    for ex in records[:limit]:
        ex_id = ex.get('_id', 'unknown')
        supporting = ex.get('supporting_facts', [])
        gold_chunk_ids = set()
        supporting_titles = []
        for title, sent_id in supporting:
            supporting_titles.append(title)
            for cid in supporting_chunk_ids(ex_id, title, sent_id, context_lookup, chunk_size, stride):
                gold_chunk_ids.add(cid)
        eval_rows.append({
            'id': ex_id,
            'q': ex.get('question', ''),
            'answer': ex.get('answer', ''),
            'type': ex.get('type', ''),
            'level': ex.get('level', ''),
            'supporting_titles': sorted(set(supporting_titles)),
            'gold_chunk_ids': sorted(gold_chunk_ids),
        })
    return eval_rows


def main():
    parser = argparse.ArgumentParser(description='Prepare HotpotQA corpus + eval files from local JSON.')
    parser.add_argument('--input-json', required=True, help='Path to hotpot_dev_distractor_v1.json or similar local file')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--chunk-size', type=int, default=3, help='Number of sentences per chunk')
    parser.add_argument('--stride', type=int, default=2, help='Sliding window stride over sentences')
    parser.add_argument('--limit', type=int, default=None, help='Optional limit on number of examples to prepare')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    records = load_hotpot_records(args.input_json)
    if args.limit is not None:
        records = records[:args.limit]

    corpus, context_lookup = build_corpus(records, chunk_size=args.chunk_size, stride=args.stride)
    eval_rows = build_eval(records, context_lookup, chunk_size=args.chunk_size, stride=args.stride, limit=args.limit)

    corpus_path = os.path.join(args.output_dir, 'hotpot_corpus.jsonl')
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for row in corpus:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    eval_path = os.path.join(args.output_dir, 'hotpot_eval.json')
    with open(eval_path, 'w', encoding='utf-8') as f:
        json.dump(eval_rows, f, ensure_ascii=False, indent=2)

    stats = {
        'num_examples': len(records),
        'num_chunks': len(corpus),
        'chunk_size': args.chunk_size,
        'stride': args.stride,
        'avg_chunks_per_example': (len(corpus) / len(records)) if records else 0.0,
        'corpus_path': corpus_path,
        'eval_path': eval_path,
    }
    with open(os.path.join(args.output_dir, 'prepare_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
