# Detecting-PSI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24950406.svg)](https://doi.org/10.5281/zenodo.24950406)

Lexicon-based detection of parasocial, fandom, and shielding cues in social media posts.

This is the coding script for the pilot analysis in:

> Gautreaux, R. J. (forthcoming). Parasocial shielding: A computational analysis of audience defense in celebrity controversy. In *Para-Social Media: A New Era of Parasocial Interaction and Media Evolution*. Lexington Books.

## What it does

`broadened_pass.py` normalizes each post (lowercase, removes URLs, @mentions and the # symbol) and flags it when it contains a phrase from any of three lexicons:

| Construct | Categories |
|---|---|
| Parasocial | affective attachment, empathy |
| Fandom | collective identity, boundary policing |
| Shielding | contextual defense, counterattack |

A post can carry more than one flag. The script prints counts, percentages and pairwise overlaps, and writes a CSV with per-post flags for manual auditing.

This is a high-recall, phrase-matching first pass, not a validated classifier. Flagged posts should be checked by human coders before drawing conclusions.

## Usage

```
pip install -r requirements.txt
python broadened_pass.py posts.csv
python broadened_pass.py posts.csv --output scored.csv
```

The input CSV needs a text column named one of: `clean_text`, `text`, `tweet`, `tweet_text`, `full_text`, `content`, `body`, `message`.

## Data

The posts analyzed in the chapter are not included here, because platform terms restrict redistributing post content. Researchers who want to replicate the analysis can contact the author.

## Related

- [LDA-topic-modeling](https://github.com/RyanGautreaux/LDA-topic-modeling): topic model used alongside this script in the same chapter.

## Citation

Gautreaux, R. J. (2026). *Detecting-PSI: Lexicon-based detection of parasocial, fandom, and shielding cues* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24950406

GitHub's "Cite this repository" button gives other formats.

## License

MIT. See `LICENSE`.
