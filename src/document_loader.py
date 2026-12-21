
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

def load_pdf_documents(folder_path):

    folder = Path(folder_path)

    documents = []

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF documents found.")

    for pdf_file in pdf_files:

        loader = PyPDFLoader(str(pdf_file))

        pages = loader.load()

        for page in pages:
            page.metadata["source"] = pdf_file.name

        documents.extend(pages)

    return documents