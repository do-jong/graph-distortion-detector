"""Run a frozen comparison arm on one stored image without a training dataset."""
import argparse
from pathlib import Path

from benchmark.prepare import write_json
from .inference import DEFAULT_BUNDLE, GraphRecognizer


def infer(image, bundle=DEFAULT_BUNDLE, arm=None):
    with GraphRecognizer(bundle=bundle, arm=arm) as recognizer:
        return recognizer.predict_file(image)


def main():
    parser = argparse.ArgumentParser(description='저장 이미지 한 장에서 그래프와 표기 숫자를 찾습니다.')
    parser.add_argument('image',type=Path)
    parser.add_argument('--arm',choices=tuple('ABCDEFG'))
    parser.add_argument('--bundle',type=Path,default=DEFAULT_BUNDLE)
    parser.add_argument('--output',type=Path,default=Path('prediction.json'))
    args = parser.parse_args()
    result = infer(args.image,args.bundle,args.arm)
    write_json(args.output,result)
    print(f"그래프 {len(result['graphs'])}개 · 숫자 {len(result['numbers'])}개 · {args.output}")


if __name__=='__main__':
    main()
