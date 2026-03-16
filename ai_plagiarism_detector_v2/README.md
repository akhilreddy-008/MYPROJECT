# AI Plagiarism Detector V2

This upgraded version supports:
- text and abstract analysis
- code similarity detection
- simple file upload for txt/code files
- login/register with email and password
- dark/light theme toggle
- history of last 10 analyses
- matched sources and sentence/line highlights

## Run

```bash
pip install -r requirements.txt
python app.py
```

Open in browser:

```text
http://127.0.0.1:5000
```

## Supported uploads
- .txt
- .py
- .java
- .c
- .cpp
- .js
- .html
- .css
- .md

## Demo tip
If you want a very high plagiarism score, paste text that is very similar to one of the entries in `dataset/source_texts.csv`.
