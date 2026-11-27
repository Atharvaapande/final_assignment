from agents.docAgent import docAgent


def use_docs_agent(file_path: str, problem: str) -> str:
    """Reads and analyzes a document, spreadsheet, or code file (.pdf, .docx, .xlsx, .csv, .py) and answers the question.

    Args:
        file_path: Path to the local file.
        problem: Question or task to answer from the file.
    """
    ans = docAgent.run(
        f"Read the file at '{file_path}' and answer this question:\n{problem}"
    )
    return str(ans).strip().strip("*`\"' ")
