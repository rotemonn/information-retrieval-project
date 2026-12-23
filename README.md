# IR project - search engine for wikipedia

Final project of the Information Retrieval course.

Server: http://104.154.146.89:8080

Bucket with all the index data: gs://ir-bucket-322991910

## Files

- `search_frontend.py` - the flask server with the 6 functions. it loads the indexes and the dicts when it starts.
- `inverted_index_gcp.py` - staff code for the inverted index (we only changed PROJECT_ID).
- `build_indexes_gcp.ipynb` - pyspark notebook that we ran on the dataproc cluster. builds the title index, the anchor index and the doc length + norm of every doc. the body index and the pagerank are from assignment 3.
- `build_dicts_colab.ipynb` - colab notebook that builds id2title, pagerank and pageviews dicts.
- `experiments_colab.ipynb` - colab notebook where we wrote and tested the functions, and checked every version of search on the train queries.
- `run_frontend_in_gcp.sh`, `startup_script_gcp.sh` - staff scripts for the instance. we changed the machine to e2-highmem-2 with 30GB disk and added the commands that copy the data from the bucket.

## How it works

All the functions use the tokenizer and stopwords from assignment 3 (gcp part), without stemming.

- search_body: tf-idf + cosine on the body index.
- search_title / search_anchor: count how many different query words are in the title / anchor text.
- get_pagerank / get_pageview: from the dicts (0 if the id is not there).
- search: BM25 on the body + title score + anchor score (weights 0.6, 0.2, 0.2), then we add the page views (weight 0.3) to the top 200.

In the anchor index the words of a link from page A to page B are added to page B.

To make it fast we copy the indexes to the disk of the instance, and read the posting lists with numpy instead of the loop in the staff code.

## Results on the train queries

| version | quality (P@5, F1@30) | P@10 | time (sec) |
|---|---|---|---|
| search_body (tf-idf cosine) | 0.16 | 0.237 | 1.28 |
| BM25 | 0.315 | 0.43 | 1.21 |
| BM25 + title | 0.404 | 0.54 | 1.76 |
| BM25 + title + anchor | 0.465 | 0.62 | 1.99 |
| + page views | 0.532 | 0.71 | 1.97 |
| same with numpy | 0.534 | 0.71 | 0.09 |

On the server from colab: 0.534, 0.3 sec per query.

## Run

The commands are in `run_frontend_in_gcp.sh`. After the data is on the instance:

```
nohup ~/venv/bin/python ~/search_frontend.py > ~/frontend.log 2>&1 &
```
