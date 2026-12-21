# first module is opening the file and storing the data into a variable
import voyageai
import os
import vector_db
from dotenv import load_dotenv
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
print(len(sections))
print(len(embeds))


# 4 - once we get the list of numbers, next is storing that list (with it's respective text - )
#            vector DB.

db = vector_db.SimpleVectorDB()
for i, (section, emb) in enumerate(zip(sections, embeds)):
    db.insert(
        chunk_id=f"chunk_{i}",
        embedding=emb,
        text=section,
        metadata={"source": "report.md", "section": i}
    )


# 5 - when user's query arrives search it up and retrieve closest chunk

results = db.search(embed_query("talk about scientific experimentation and materials mr White! yeah Science!"), k=2)
# results = db.search(embed_query("talk about legal things"), k=2)
for chunk_id, score, text in results:
    # print(f"[{score:.3f}] {chunk_id}: {text[:80]}...")
    print(f"[{score.item():.3f}] {chunk_id}: {text[:80]}...")


# 6 - add that to message req before sending it to groq/claude 


