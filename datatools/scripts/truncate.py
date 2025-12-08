from functools import partial

from tqdm import tqdm

from typing import Optional

import numpy as np
from pathlib import Path

from simple_parsing import ArgumentParser, field
from dataclasses import dataclass

from datatools.load import load, LoadOptions
from datatools.process import process, ProcessOptions
from streaming.base.array import Array


def unpack_fn(data: Array, process_id: int, max_length: int):
    for i in tqdm(range(len(data)), desc=f"Process {process_id}"):
        item = data[i]
        input_ids = item["input_ids"]
        indices = item["indices"]
        
        if len(input_ids) <= max_length:
            yield item
        else:
            input_ids = input_ids[:max_length]
            indices = np.array([(start, min(end, max_length)) for start, end in indices if start < max_length], dtype=np.int32)
    
            new_item = {
                "input_ids": input_ids,
                "indices": indices
            }
            
            if "mask" in item:
                new_item["mask"] = item["mask"][:max_length]
                
            yield new_item


def main():
    parser = ArgumentParser()

    parser.add_argument("inputs", type=Path, nargs="+", help="Input dataset paths")
    parser.add_argument("output", type=Path, help="Output dataset path")

    parser.add_argument("--max_length", type=int, help="Maximum length of the truncated sequences")

    parser.add_arguments(LoadOptions, dest="load_options")
    parser.add_arguments(ProcessOptions, dest="process_options")

    args = parser.parse_args()

    print("Arguments:", args)
    dataset = load(*args.inputs, options=args.load_options)
    N = len(dataset)
    print(f"Loaded dataset with {N} samples")

    process(dataset,
            partial(unpack_fn, max_length=args.max_length),
            args.output,
            args.process_options)


if __name__ == "__main__":
    main()
