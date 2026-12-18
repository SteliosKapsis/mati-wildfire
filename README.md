# Twitter Activity Analysis: the 2018 Mati Wildfire

A computational analysis of about 289,000 tweets about the July 2018 wildfire in Mati, Greece, collected through the Twitter API from the day of the fire (23 July 2018) to April 2023. It looks at how activity rose and fell over time, who drove the conversation, and how information spread.

**Stack:** Python, pandas, spaCy (Greek model), matplotlib, seaborn

## What the analysis covers

- **Text cleaning** for Greek tweets: removing accents and punctuation, tokenisation and stop-word removal with spaCy
- **Keyword filtering** to keep only tweets relevant to the fire
- **Activity over time:** daily tweet volume, with bursts detected as days more than two standard deviations above a 7-day rolling average
- **Author activity ranking:** each author scored on tweet volume, activity span and posting frequency (saved to `author_activity_ranking.csv`)
- **Engagement:** likes, retweets and replies per author, engagement rate per tweet, and each author's ratio of retweets to original posts
- **Term frequencies:** most common terms in the cleaned tweets
- **Burst origin:** which users posted first in each burst and which ones amplified it

## Running it

```bash
pip install pandas matplotlib seaborn spacy tqdm
python -m spacy download el_core_news_sm
python mati.py
```

The script reads `mati.csv` from the same folder.

## Files

- `mati.py`: the analysis
- `mati.csv`: the tweet dataset
- `author_activity_ranking.csv`: output of the author ranking
- `Summary in English.pdf`: summary of the method and findings
- `Computantional Assignment.pdf`, `FINAL_ASSIGNMENT_2024_2025.pdf`: the assignment brief and report
