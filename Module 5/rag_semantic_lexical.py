import voyageai
import os
import vector_db
import bm25
from dotenv import load_dotenv
from collections import defaultdict
load_dotenv() 

vo = voyageai.Client(api_key=os.environ.get("VOYAGE_API_KEY"))
with open('report.md','r') as reader:
    data = reader.read()


# 2 - take that data (string) and convert it into array of texts separated by sentences

# i/p - dataset (str)
# o/p - array of separated sentences
# data = "Executive Summary"

def create_section(dataset):
    # spit = dataset.split('##')
    spit = [p for p in dataset.split("##") if p]
    return spit


# 3 - take the array of strings and embed each of em

#- i/p - array (of strings separated by ##)
#- o/p - array (of floating numbers)

def embed_nums(chunks):

    # for each_chunk in chunks:
    get_fn = vo.embed(texts=chunks,model='voyage-4-large',input_type='document')
    result = get_fn.embeddings
    return result

def embed_query(query: str) -> list[float]:
   
    result = vo.embed(texts=[query], model='voyage-4-large', input_type='query')
    return result.embeddings[0]


sections  = create_section(data)
# print(net)
embeds = embed_nums(sections)



# 4 - once we get the list of numbers, next is storing that list (with it's respective text - )
#            vector DB.

vect_db = vector_db.SimpleVectorDB()
for i, (section, emb) in enumerate(zip(sections, embeds)):
    vect_db.insert(
        chunk_id=f"chunk_{i}",
        embedding=emb,
        text=section,
        metadata={"source": "report.md", "section": i}
    )

bm25 = bm25.SimpleBM25()
bm25.index(sections)


# 5 - when user's query arrives search it up and retrieve closest chunk
query = "talk about scientific experimentation and materials mr White! yeah Science!"
vector_results = vect_db.search(embed_query(query), k=2)
lexical_results = bm25.search(query, k=5)   

# Extract just the IDs in rank order
vec_ids = [r[0] for r in vector_results]
lex_ids = [r[0] for r in lexical_results]

def rrf_fuse(lists: list[list[str]], k: int = 60, top_k: int = 3) -> list[tuple[str, float]]:
    scores = defaultdict(float)
    for ranked_list in lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]   


# results = db.search(embed_query("talk about legal things"), k=2)
fused = rrf_fuse([vec_ids, lex_ids], k=60, top_k=3)
print(fused)
