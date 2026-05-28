import pdfplumber
from docx import Document

def pdf_extracter(file_path):

    text = ""
    if not (
    file_path.endswith(".pdf")
    or file_path.endswith(".docx")):

        return {    
        "error": "Unsupported file format"
    }   
    # PDF files
    if file_path.endswith(".pdf"):

        with pdfplumber.open(file_path) as pdf:

            for page in pdf.pages:

                extracted = page.extract_text()

                if extracted:

                    text += extracted + "\n"

    # DOCX / DOC files
    else:

        doc = Document(file_path)

        for para in doc.paragraphs:

            if para.text.strip():

                text += para.text + "\n"

    return text.strip()