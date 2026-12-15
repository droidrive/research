from pathlib import Path
from tempfile import TemporaryDirectory

from index import build, search


def main():
    documents = [
        ("greenhouse", "The moonbase greenhouse grows basil under violet lamps."),
        ("hangar", "The moonbase hangar holds two ice survey rovers."),
        ("radio", "The radio room relays supply schedules to visiting crews."),
    ]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "articles.idx"
        build(documents, path)
        for document_id, score, start in search(path, "Where does the crew grow herbs?", k=3):
            print(document_id, round(score, 3), start)


if __name__ == "__main__":
    main()
