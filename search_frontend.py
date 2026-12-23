from flask import Flask, request, jsonify
import os
import re
import math
import pickle
from collections import Counter
from contextlib import closing

import numpy as np
import nltk
from nltk.corpus import stopwords

from inverted_index_gcp import InvertedIndex, MultiFileReader, TUPLE_SIZE

# all the data is in the same folder as this file:
#   indexes/postings_gcp, indexes/postings_title, indexes/postings_anchor  (copied from the bucket)
#   id2title.pkl, pagerank.pkl, pageviews.pkl, dl_arr.npy, norm_arr.npy
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BODY_DIR = os.path.join(BASE_DIR, 'indexes', 'postings_gcp')
TITLE_DIR = os.path.join(BASE_DIR, 'indexes', 'postings_title')
ANCHOR_DIR = os.path.join(BASE_DIR, 'indexes', 'postings_anchor')


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False


# ---------------- tokenizer (same as assignment 3, gcp part) ----------------
nltk.download('stopwords', quiet=True)
english_stopwords = frozenset(stopwords.words('english'))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]
all_stopwords = english_stopwords.union(corpus_stopwords)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    tokens = [token.group() for token in RE_WORD.finditer(text.lower())]
    return [t for t in tokens if t not in all_stopwords]


# ---------------- load everything once, when the server starts ----------------
def load_pickle(file_name):
    with open(os.path.join(BASE_DIR, file_name), 'rb') as f:
        return pickle.load(f)

body_index = InvertedIndex.read_index(BODY_DIR, 'index')
title_index = InvertedIndex.read_index(TITLE_DIR, 'index')
anchor_index = InvertedIndex.read_index(ANCHOR_DIR, 'index')

id2title = load_pickle('id2title.pkl')
pagerank = load_pickle('pagerank.pkl')
pageviews = load_pickle('pageviews.pkl')
dl_arr = np.load(os.path.join(BASE_DIR, 'dl_arr.npy'))      # doc length, index = doc id
norm_arr = np.load(os.path.join(BASE_DIR, 'norm_arr.npy'))  # tf-idf norm, index = doc id

N = len(id2title)
avg_dl = 319.48   # average doc length, computed from doc_len in colab

# weights of the final search (chosen on the train queries)
W_BODY, W_TITLE, W_ANCHOR, W_PAGEVIEWS = 0.6, 0.2, 0.2, 0.3
TOP_K = 10000


# ---------------- helper functions ----------------
def read_posting_np(index, base_dir, word):
    # same as read_a_posting_list of the staff, but decode all the bytes at once with numpy
    # every posting is 6 bytes: 4 bytes doc_id, 2 bytes tf (big endian)
    if word not in index.posting_locs:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    with closing(MultiFileReader(base_dir)) as reader:
        b = reader.read(index.posting_locs[word], index.df[word] * TUPLE_SIZE)
    arr = np.frombuffer(b, dtype=np.dtype([('doc_id', '>u4'), ('tf', '>u2')]))
    return arr['doc_id'].astype(np.int64), arr['tf'].astype(np.float64)

def sum_by_doc(id_list, score_list):
    # put together the lists of all the query words, and add up the scores of the same doc
    if len(id_list) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    doc_ids = np.concatenate(id_list)
    scores = np.concatenate(score_list)
    unique_ids, inverse = np.unique(doc_ids, return_inverse=True)
    return unique_ids, np.bincount(inverse, weights=scores)

def top_k(doc_ids, scores, k, norm=True):
    # the k docs with the best scores, as a dict doc_id -> score
    # norm=True divides by the max score, so the scores are between 0 and 1
    if len(doc_ids) == 0:
        return {}
    if len(doc_ids) > k:
        best = np.argpartition(-scores, k)[:k]
        doc_ids, scores = doc_ids[best], scores[best]
    if norm and scores.max() > 0:
        scores = scores / scores.max()
    return dict(zip(doc_ids.tolist(), scores.tolist()))

def sorted_results(doc_ids, scores, n=None):
    # (wiki_id, title) from the best score to the worst. n=None returns all of them
    order = np.argsort(-scores, kind='stable')
    if n is not None:
        order = order[:n]
    return [(str(doc_id), id2title.get(doc_id, '')) for doc_id in doc_ids[order].tolist()]

def bm25_body(query, k1=1.5, b=0.75):
    # BM25 like in assignment 4
    id_list, score_list = [], []
    for word in set(tokenize(query)):
        if word not in body_index.df:
            continue
        df = body_index.df[word]
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        doc_ids, tfs = read_posting_np(body_index, BODY_DIR, word)
        dl = dl_arr[doc_ids]
        id_list.append(doc_ids)
        score_list.append(idf * tfs * (k1 + 1) / (tfs + k1 * (1 - b + b * dl / avg_dl)))
    return sum_by_doc(id_list, score_list)

def title_scores(query):
    # fraction of the different query words that are in the title (binary)
    query_words = set(tokenize(query))
    id_list, score_list = [], []
    for word in query_words:
        doc_ids, tfs = read_posting_np(title_index, TITLE_DIR, word)
        id_list.append(doc_ids)
        score_list.append(np.ones(len(doc_ids)))
    doc_ids, counts = sum_by_doc(id_list, score_list)
    return doc_ids, counts / max(len(query_words), 1)

def anchor_scores(query):
    # sum of log(1 + tf) of the query words in the anchor text to the article
    id_list, score_list = [], []
    for word in set(tokenize(query)):
        doc_ids, tfs = read_posting_np(anchor_index, ANCHOR_DIR, word)
        id_list.append(doc_ids)
        score_list.append(np.log(1 + tfs))
    return sum_by_doc(id_list, score_list)

def anchor_counts(query):
    # number of different query words in the anchor text to the article (binary)
    id_list, score_list = [], []
    for word in set(tokenize(query)):
        doc_ids, tfs = read_posting_np(anchor_index, ANCHOR_DIR, word)
        id_list.append(doc_ids)
        score_list.append(np.ones(len(doc_ids)))
    return sum_by_doc(id_list, score_list)


# ---------------- the six functions ----------------
@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # 1. text score: BM25 on the body + title + anchor, the best TOP_K docs of every index
    body = top_k(*bm25_body(query), TOP_K)
    title = top_k(*title_scores(query), TOP_K, norm=False)
    anchor = top_k(*anchor_scores(query), TOP_K)
    text = Counter()
    for doc_id, score in body.items():
        text[doc_id] += W_BODY * score
    for doc_id, score in title.items():
        text[doc_id] += W_TITLE * score
    for doc_id, score in anchor.items():
        text[doc_id] += W_ANCHOR * score

    # 2. add page views (log, normalized) to the 200 best candidates
    candidates = text.most_common(200)
    pv = {}
    for doc_id, score in candidates:
        pv[doc_id] = math.log(1 + pageviews.get(doc_id, 0))
    max_pv = max(pv.values()) if len(pv) > 0 and max(pv.values()) > 0 else 1
    final = Counter()
    for doc_id, score in candidates:
        final[doc_id] = score + W_PAGEVIEWS * pv[doc_id] / max_pv

    for doc_id, score in final.most_common(100):
        res.append((str(doc_id), id2title.get(doc_id, '')))
    # END SOLUTION
    return jsonify(res)

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the
        staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # tf-idf weight of every query word, idf = log10(N / df) like the doc norms
    query_weights = {}
    for word, tf in Counter(tokenize(query)).items():
        if word in body_index.df:
            query_weights[word] = tf * math.log10(N / body_index.df[word])
    if len(query_weights) == 0:
        return jsonify(res)

    # dot product between the query and the articles
    id_list, score_list = [], []
    for word, q_weight in query_weights.items():
        idf = math.log10(N / body_index.df[word])
        doc_ids, tfs = read_posting_np(body_index, BODY_DIR, word)
        id_list.append(doc_ids)
        score_list.append(tfs * idf * q_weight)
    doc_ids, scores = sum_by_doc(id_list, score_list)

    # cosine - divide by the norm of the article and the norm of the query
    query_norm = math.sqrt(sum(w ** 2 for w in query_weights.values()))
    scores = scores / (norm_arr[doc_ids] * query_norm)
    res = sorted_results(doc_ids, scores, 100)
    # END SOLUTION
    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords. For example, a document
        with a title that matches two distinct query words will be ranked before a
        document with a title that matches only one distinct query word,
        regardless of the number of times the term appeared in the title (or
        query).

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    doc_ids, scores = title_scores(query)
    res = sorted_results(doc_ids, scores)
    # END SOLUTION
    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD
        IN THE ANCHOR TEXT of articles, ordered in descending order of the
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page.
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment
        3 (GCP part) to do the tokenization and remove stopwords. For example,
        a document with a anchor text that matches two distinct query words will
        be ranked before a document with anchor text that matches only one
        distinct query word, regardless of the number of times the term appeared
        in the anchor text (or query).

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    doc_ids, counts = anchor_counts(query)
    res = sorted_results(doc_ids, counts)
    # END SOLUTION
    return jsonify(res)

@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    for wiki_id in wiki_ids:
        # pages that are not in the graph get 0
        res.append(pagerank.get(int(wiki_id), 0))
    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    for wiki_id in wiki_ids:
        # pages with no views in august 2021 get 0
        res.append(pageviews.get(int(wiki_id), 0))
    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    # debug=False: with debug=True flask starts the app twice and loads all the data twice
    app.run(host='0.0.0.0', port=8080, debug=False)
