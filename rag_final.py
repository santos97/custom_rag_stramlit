import os
from pathlib import Path
import pickle

import streamlit as st
import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# ---------------------------------------------------------
# App Configuration
# ---------------------------------------------------------
st.set_page_config(page_title="Custom RAG Application", layout="wide")

st.title("Custom RAG Application")
st.caption("Embedding: all-MiniLM-L6-v2 | Generation: flan-t5-small")

# ---------------------------------------------------------
# Path Configuration (DO NOT CHANGE NAMES)
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent

MODELS_DIR = PROJECT_ROOT / "models"
EMBEDDING_MODEL_DIR = MODELS_DIR / "all-MiniLM-L6-v2"
GEN_MODEL_DIR = MODELS_DIR / "flan-t5-small"

UPLOAD_UI_DIR = PROJECT_ROOT / "to_upload _from_UI"
UPLOAD_DISK_DIR = PROJECT_ROOT / "to_upload _from_disk"

DB_DIR = PROJECT_ROOT / "db"
FAISS_INDEX_PATH = DB_DIR / "faiss.index"
METADATA_PATH = DB_DIR / "metadata.pkl"

# ---------------------------------------------------------
# Helper: Folder Validation
# ---------------------------------------------------------
def validate_required_folders():
    required_folders = {
        "Embedding model folder": EMBEDDING_MODEL_DIR,
        "Generation model folder": GEN_MODEL_DIR,
        "UI upload folder": UPLOAD_UI_DIR,
        "Disk upload folder": UPLOAD_DISK_DIR,
    }

    missing = []
    for name, path in required_folders.items():
        if not path.exists():
            missing.append(f"{name}: {path}")

    return missing


def ensure_db_dir():
    DB_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Persistence: Metadata (pickle)
# ---------------------------------------------------------
def load_metadata():
    if not METADATA_PATH.exists():
        return []
    try:
        with open(METADATA_PATH, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, list):
            return data
        return []
    except Exception:
        return []


def save_metadata(metadata_list):
    ensure_db_dir()
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata_list, f)


def load_faiss_index():
    """
    Loads FAISS index from disk if it exists.
    Returns: faiss.Index or None
    """
    if not FAISS_INDEX_PATH.exists():
        return None
    try:
        return faiss.read_index(str(FAISS_INDEX_PATH))
    except Exception:
        return None


def save_faiss_index(index):
    """
    Saves FAISS index to disk.
    In Step 1, index may be None (we don't create it yet).
    """
    if index is None:
        return
    ensure_db_dir()
    faiss.write_index(index, str(FAISS_INDEX_PATH))


def read_txt_file(file_path: Path) -> str:
    """Read a .txt file safely as UTF-8 (fallback: ignore errors)."""
    return file_path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    """
    Deterministic character-based chunking.
    Returns a list of chunk strings (original text slices).
    """
    text = text.strip()
    if not text:
        return []

    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 4)

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


@st.cache_resource
def load_embedding_model():
    """Load all-MiniLM-L6-v2 from local folder."""
    return SentenceTransformer(str(EMBEDDING_MODEL_DIR))


@st.cache_resource
def load_generation_pipeline():
    """Load flan-t5-small from local folder."""
    return pipeline("text2text-generation", model=str(GEN_MODEL_DIR))


def build_metadata_entries(chunks, source_filename: str, source_type: str):
    """Create metadata dicts aligned 1:1 with chunk vectors."""
    entries = []
    for ch in chunks:
        entries.append(
            {
                "source_filename": source_filename,
                "source_type": source_type,   # "disk" or "ui"
                "chunk_text": ch,             # original chunk
            }
        )
    return entries

def get_already_indexed_filenames(metadata_list):
    """Return a set of filenames already present in metadata."""
    return set(m.get("source_filename") for m in metadata_list if isinstance(m, dict))


def add_disk_folder_to_db_batch(index, metadata_list, folder_path: Path):
    """
    Efficiently index all .txt files in folder_path without overwriting.
    Skips files already indexed (by filename).
    Persists FAISS + metadata at the end.
    """
    try:
        txt_files = sorted([p for p in folder_path.glob("*.txt") if p.is_file()])
        if not txt_files:
            return index, metadata_list, 0, 0, 0  # added_files, skipped_files, added_chunks
        already = get_already_indexed_filenames(metadata_list)
        files_to_add = [p for p in txt_files if p.name not in already]
        skipped_files = len(txt_files) - len(files_to_add)

        all_chunks = []
        chunk_sources = [] 
        for fp in files_to_add:
            text = read_txt_file(fp)
            chunks = chunk_text(text, chunk_size=800, overlap=100)
            for ch in chunks:
                all_chunks.append(ch)
                chunk_sources.append(fp.name)

        if not all_chunks:
            return index, metadata_list, 0, skipped_files, 0

        model = load_embedding_model()
        vecs = model.encode(all_chunks).astype("float32")

        if index is None:
            index = faiss.IndexFlatL2(int(vecs.shape[1]))

        index.add(vecs)

        # Append aligned metadata
        for ch, fname in zip(all_chunks, chunk_sources):
            metadata_list.append(
                {
                    "source_filename": fname,
                    "source_type": "disk",
                    "chunk_text": ch,
                }
            )

        save_faiss_index(index)
        save_metadata(metadata_list)
    except Exception as e:
        print("Error savinf index or metadata")
    return index, metadata_list, len(files_to_add), skipped_files, len(all_chunks)


def add_uploaded_files_to_db(index, metadata_list, uploaded_files):
    """
    Index uploaded .txt files from Streamlit uploader.
    Skips files already indexed (by filename).
    Persists FAISS + metadata at the end.
    """
    if not uploaded_files:
        return index, metadata_list, 0, 0, 0  # added_files, skipped_files, added_chunks

    already = get_already_indexed_filenames(metadata_list)

    all_chunks = []
    chunk_sources = []
    added_files = 0
    skipped_files = 0

    for uf in uploaded_files:
        fname = uf.name
        if fname in already:
            skipped_files += 1
            continue

        raw = uf.getvalue()
        text = raw.decode("utf-8", errors="ignore")
        chunks = chunk_text(text, chunk_size=800, overlap=100)

        for ch in chunks:
            all_chunks.append(ch)
            chunk_sources.append(fname)

        added_files += 1

    if not all_chunks:
        return index, metadata_list, added_files, skipped_files, 0

    model = load_embedding_model()
    vecs = model.encode(all_chunks).astype("float32")

    if index is None:
        index = faiss.IndexFlatL2(int(vecs.shape[1]))

    index.add(vecs)

    for ch, fname in zip(all_chunks, chunk_sources):
        metadata_list.append(
            {
                "source_filename": fname,
                "source_type": "ui",
                "chunk_text": ch,
            }
        )

    save_faiss_index(index)
    save_metadata(metadata_list)

    return index, metadata_list, added_files, skipped_files, len(all_chunks)


def retrieve_top_k(index, metadata_list, query: str, k: int = 3):
    """
    Embed query, search FAISS, return list of result dicts:
    {"rank": int, "faiss_id": int, "score": float, "metadata": dict}
    """
    query = (query or "").strip()
    if not query or index is None or int(getattr(index, "ntotal", 0)) == 0:
        return []

    model = load_embedding_model()
    qvec = model.encode([query]).astype("float32")

    k = min(k, int(getattr(index, "ntotal", 0)))
    distances, indices = index.search(qvec, k)

    results = []
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
        idx_int = int(idx)
        if idx_int < 0 or idx_int >= len(metadata_list):
            continue
        results.append(
            {
                "rank": rank,
                "faiss_id": idx_int,
                "score": float(dist),
                "metadata": metadata_list[idx_int],
            }
        )
    return results


def clear_index_everywhere():
    """Deletes persisted DB files and clears in-memory/session state."""
    if FAISS_INDEX_PATH.exists():
        try:
            FAISS_INDEX_PATH.unlink()
        except Exception:
            pass

    st.session_state["faiss_index"] = None
    st.session_state["last_retrieval"] = []
    st.session_state["selected_chunk_ids"] = []
    st.session_state["step8_selected_labels"] = []
    st.session_state['step7_question']=''
    st.session_state["index_intentionally_cleared"] = True

def rebuild_index_from_metadata(metadata_list):
    """
    Rebuild FAISS index from existing metadata if index file is missing.
    """
    if not metadata_list:
        return None

    model = load_embedding_model()

    all_chunks = [m["chunk_text"] for m in metadata_list if "chunk_text" in m]

    if not all_chunks:
        return None

    vecs = model.encode(all_chunks).astype("float32")

    index = faiss.IndexFlatL2(int(vecs.shape[1]))
    index.add(vecs)

    save_faiss_index(index)
    st.session_state["index_intentionally_cleared"] = False
    return index

ensure_db_dir()

if "faiss_index" not in st.session_state:
    st.session_state["faiss_index"] = load_faiss_index()

if "metadata" not in st.session_state:
    st.session_state["metadata"] = load_metadata()

faiss_index = st.session_state["faiss_index"]
metadata = st.session_state["metadata"]

# if st.session_state["faiss_index"] is None and metadata:
#     st.session_state["faiss_index"] = rebuild_index_from_metadata(metadata)


with st.expander("Upload Documents & Index Controls", expanded=False):

    st.markdown("##### Load from Disk:")

    if st.button(" Load files - Disk", key='loadfromdisk_btn'):
        try:
            if (st.session_state["faiss_index"] is None and st.session_state["metadata"] and  st.session_state["index_intentionally_cleared"]):
                print('calling rebuild_index_from_metadata as index_intentionally_cleared is ', st.session_state["index_intentionally_cleared"])
                st.session_state["faiss_index"] = rebuild_index_from_metadata(st.session_state["metadata"])

            before_vectors = int(getattr(st.session_state["faiss_index"], "ntotal", 0)) if st.session_state["faiss_index"] is not None else 0
            before_meta = len(st.session_state["metadata"])

            faiss_index, metadata, added_files, skipped_files, added_chunks = add_disk_folder_to_db_batch(
                st.session_state["faiss_index"], st.session_state["metadata"], UPLOAD_DISK_DIR
            )

            st.session_state["faiss_index"] = faiss_index
            st.session_state["metadata"] = metadata

            after_vectors = int(getattr(st.session_state["faiss_index"], "ntotal", 0)) if st.session_state["faiss_index"] is not None else 0
            after_meta = len(st.session_state["metadata"])

            st.success("Disk batch indexing complete and persisted to disk.")
            st.write(f"Files added: {added_files}")
            st.write(f"Files skipped (already indexed): {skipped_files}")
            st.write(f"Chunks added: {added_chunks}")
            st.write(f"Vectors: {before_vectors} --> {after_vectors}")
            st.write(f"Metadata entries: {before_meta} --> {after_meta}")

            # st.rerun()
        except Exception as e:
            st.error(f"Disk batch indexing failed: {e}")
            print('run not success')


    st.markdown("##### Upload Files via UI:")

    uploaded = st.file_uploader(
        "Drag and drop .txt files here",
        type=["txt"],
        accept_multiple_files=True,
        key="ui_uploader_step6",
    )

    if uploaded:
    # st.button("Upload to DB", key='ui_upload_btn'):
        try:
            if (st.session_state["faiss_index"] is None and st.session_state["metadata"] and  st.session_state["index_intentionally_cleared"]):
                st.session_state["faiss_index"] = rebuild_index_from_metadata(st.session_state["metadata"])

            before_vectors = int(getattr(st.session_state["faiss_index"], "ntotal", 0)) if st.session_state["faiss_index"] is not None else 0
            before_meta = len(st.session_state["metadata"])

            faiss_index, metadata, added_files, skipped_files, added_chunks = add_uploaded_files_to_db(
                st.session_state["faiss_index"], st.session_state["metadata"], uploaded
            )
            st.session_state["faiss_index"] = faiss_index
            st.session_state["metadata"] = metadata

            after_vectors = int(getattr(st.session_state["faiss_index"], "ntotal", 0)) if st.session_state["faiss_index"] is not None else 0
            after_meta = len(st.session_state["metadata"])

            st.success("UI upload indexing complete and persisted to disk.")
            st.write(f"Files added: {added_files}")
            st.write(f"Files skipped (already indexed): {skipped_files}")
            st.write(f"Chunks added: {added_chunks}")
            st.write(f"Vectors: {before_vectors} --> {after_vectors}")
            st.write(f"Metadata entries: {before_meta} --> {after_meta}")
            # st.rerun()
        except Exception as e:
            st.error(f"UI upload indexing failed: {e}")
    
    st.markdown("##### Persistence Controls:")
    if st.button("Clear index (disk + memory)", key='clear_memory_btn'):
        clear_index_everywhere()
        st.toast(f'Index cleared from disk and memory.')
        print('st.session_state["faiss_index"]',st.session_state["faiss_index"])
        st.rerun()


st.markdown("### Ask a Question:")

if "last_retrieval" not in st.session_state:
    st.session_state["last_retrieval"] = []
if "selected_chunk_ids" not in st.session_state:
    st.session_state["selected_chunk_ids"] = []
if "step7_selected_map" not in st.session_state:
    st.session_state["step7_selected_map"] = {}  # {faiss_id: bool}
if "step7_select_order" not in st.session_state:
    st.session_state["step7_select_order"] = []  # [faiss_id, ...]
if "previous_question" not in st.session_state:
    st.session_state["previous_question"] = ""
if "retrieval_version" not in st.session_state:
    st.session_state["retrieval_version"] = 0
if "index_intentionally_cleared" not in st.session_state:
    st.session_state["index_intentionally_cleared"] = False


current_q = st.session_state.get("step7_question", "").strip()

if current_q != st.session_state["previous_question"] and st.session_state["previous_question"] != "":
    # If the new question is meaningful (>2 chars) and we actually had an old one
    # if len(current_q) > 2 and st.session_state["previous_question"] != "":
    st.session_state["last_retrieval"] = []
    st.session_state["selected_chunk_ids"] = []
    st.session_state["step7_selected_map"] = {}
    st.session_state["step7_select_order"] = []
    
    st.session_state["previous_question"] = current_q
    

question = st.text_area("Enter your question", key="step7_question", height=80)

if st.button("Retrieve Documents", key='retrieve_documents_btn'):
    try:

        if st.session_state["faiss_index"] is None or getattr(st.session_state["faiss_index"], "ntotal", 0) == 0:
            st.warning("The index is currently empty. Please click on load index from Disk in settings,")
            st.stop()


        st.session_state["retrieval_version"] += 1
        st.session_state["selected_chunk_ids"] = []
        st.session_state["step7_selected_map"] = {}
        st.session_state["step7_select_order"] = []
        results = retrieve_top_k(st.session_state["faiss_index"], st.session_state["metadata"], question, k=3)

        st.session_state["last_retrieval"] = results
        if not results:

            if st.session_state["faiss_index"] is None or getattr(st.session_state["faiss_index"], "ntotal", 0) == 0:
                st.warning("Make sure the DB has indexed chunks")
            elif not question or not question.strip():
                st.warning("Please ask a question!")
        else:
            best_score = results[0]["score"]
            # st.info(f"score is {best_score}")
            if best_score > 1.2:
                # st.error(f"Distance Score: {best_score:.4f}")
                st.warning("The closest match found is far from your question. I might not know the answer.")
            else:
                st.success(f"Top Match Score: {best_score:.4f} (Strong Match)")

            st.success("Retrieved top chunks.")
        # st.rerun()
    except Exception as e:
        st.error(f"Retrieval failed: {e}")

results = st.session_state.get("last_retrieval", [])
if results:
    st.subheader("Top 3 retrieved chunks (select up to 2)")
    if len(st.session_state["selected_chunk_ids"]) == 2:
        st.success("2 chunks selected and ready for generation. Click on Generate Answer.")
    else:
        st.info("Select up to 2 chunks (checkboxes) to enable generation.")
    selected_count = sum(1 for v in st.session_state["step7_selected_map"].values() if v)

    for r in results:
        md = r["metadata"]
        src = md.get("source_filename", "unknown")
        fid = int(r["faiss_id"])
        cb_key = f"step7_cb_{fid}"

        # initialize stored state if missing
        if fid not in st.session_state["step7_selected_map"]:
            st.session_state["step7_selected_map"][fid] = False

        # If already 2 are selected, disable any unchecked boxes
        disable_this = (selected_count >= 2) and (st.session_state["step7_selected_map"][fid] is False)

        doc_col, cb_col = st.columns([10, 1], vertical_alignment="top")

        with doc_col:
            st.markdown(f"**Rank {r['rank']}** — Source: `{src}`")
            st.write(md.get("chunk_text", ""))

        with cb_col:
            checked = st.checkbox(
                " ",
                value=st.session_state["step7_selected_map"][fid],
                key=cb_key + f"_v{st.session_state['retrieval_version']}",
                disabled=disable_this,
            )

        # sync map with widget value
        if checked != st.session_state["step7_selected_map"][fid]:
            st.session_state["step7_selected_map"][fid] = checked

            # recompute selection order (optional, but keeps it accurate)
            order = [x for x in st.session_state.get("step7_select_order", []) if st.session_state["step7_selected_map"].get(x)]
            if checked and fid not in order:
                order.append(fid)
            if (not checked) and fid in order:
                order.remove(fid)
            st.session_state["step7_select_order"] = order

            st.rerun()
        
    # final selected ids for generation (max 2)
    st.session_state["selected_chunk_ids"] = [
        fid for fid, v in st.session_state["step7_selected_map"].items() if v
    ]


st.markdown("### Generated Answer:")

selected_ids = st.session_state.get("selected_chunk_ids", [])
question = st.session_state.get("step7_question", "").strip()

if  len(selected_ids) == 2:
    if st.button("Generate Answer", key='generate_answer_btn'):
        try:
            gen = load_generation_pipeline()
            metadata = st.session_state["metadata"]

            chunk_a = metadata[selected_ids[0]]["chunk_text"]
            chunk_b = metadata[selected_ids[1]]["chunk_text"]

            prompt = (
                "answer: Use the provided context to write a unique, short sentance as response. "
                "Do not repeat the context word-for-word. Be conversational.\n\n"
                f"Context:\n{chunk_a}\n{chunk_b}\n\n"
                f"Question: {question}\n\n"
                "Short Answer:"
            )
            out = gen(
                prompt,
                max_new_tokens=96,
                do_sample=True,         # Change to True to allow for more creative rephrasing
                temperature=0.7,        # Add some "randomness" so it doesn't pick the most obvious (copy-pasted) word
                num_beams=4,
                repetition_penalty=1.3, # Higher penalty
                no_repeat_ngram_size=3, # Strictly prevents 3-word overlaps with the source
                early_stopping=True,
            )
            answer = out[0].get("generated_text", "").strip() if out else ""
            st.write('Your Question: ', question)
            st.write('Answer: ',answer)

        except Exception as e:
            st.error(f"Generation failed: {e}")
