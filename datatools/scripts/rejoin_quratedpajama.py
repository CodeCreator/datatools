import os
import argparse
import multiprocessing
import time
import random
from math import ceil, floor
from functools import partial, reduce
from typing import List, Optional, Tuple, Iterable
import numpy as np
import numpy.typing as npt
from tqdm import tqdm
from math import ceil

import gc

from datasets import load_from_disk, load_dataset, concatenate_datasets, Dataset

import pandas as pd

# For reference:
# |     features: {'text': {'dtype': 'string', '_type': 'Value'},
# |                'input_ids': {'feature': {'dtype': 'int32', '_type': 'Value'},
# |                              '_type': 'Sequence'},
# |                'length': {'dtype': 'int64', '_type': 'Value'},
# |                'document_position': {'dtype': 'int64', '_type': 'Value'},
# |                'document_index': {'dtype': 'int64', '_type': 'Value'},
# |                'source_domain': {'dtype': 'string', '_type': 'Value'},
# |                'writing_style_average': {'dtype': 'float64', '_type': 'Value'},
# |                'required_expertise_average': {'dtype': 'float64', '_type': 'Value'},
# |                'facts_and_trivia_average': {'dtype': 'float64', '_type': 'Value'},
# |                'educational_value_average': {'dtype': 'float64', '_type': 'Value'}},


def main(args):
    def join(items):
        doc_id = -1
        joined_items = 0

        outputs = {
            "text": [],
            "input_ids": [],
            "source_domain": [],
        }
        criterias = ["writing_style_average", "required_expertise_average", "facts_and_trivia_average", "educational_value_average"]
        for criteria in criterias:
            outputs[criteria] = []

        for i in range(len(items["text"])):
            if items['document_index'][i] == doc_id and joined_items < args.max_docs - 1:
                joined_items += 1

                outputs["text"][-1] += " " + items['text'][i]
                outputs["input_ids"][-1].extend(items['input_ids'][i])

                for criteria in criterias:
                    outputs[criteria][-1].append(items[criteria][i])
            else:
                doc_id = items['document_index'][i]
                joined_items = 0

                outputs["text"].append(items['text'][i])
                outputs["input_ids"].append(items['input_ids'][i])
                outputs["source_domain"].append(items['source_domain'][i])

                for criteria in criterias:
                    outputs[criteria].append([items[criteria][i]])

        outputs["length"] = [len(ids) for ids in outputs["input_ids"]]
        for criteria in criterias:
            outputs[criteria] = [sum(x)/len(x) for x in outputs[criteria]]

        return outputs

    dataset = load_from_disk(args.input)
    print(f"Loaded {len(dataset)} documents")

    dataset = dataset.map(join, batched=True, batch_size=1000, remove_columns=dataset.column_names)

    print(f"Done. Saving to {args.output}")
    dataset.save_to_disk(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for selecting percentile from a dataset.")
    parser.add_argument("input", type=str, help="Path to a dataset.")
    parser.add_argument("output", type=str, help="Path to the output dataset.")
    parser.add_argument("--max_docs", type=int, default=9, help="Maximum number of documents to join")

    args = parser.parse_args()
    print("Arguments:", args)
    main(args)
