# Face matching metrics - SFace

- Faces detected: 3262
- Labelled gallery faces (one named person per photo): 329 covering 213 people and 111 families

## Same-person verification (is this pair the same person?)

- Pairs of named photos: 204 same-person, 37745 different
- ROC AUC: 0.811   Equal error rate: 27.0%
- True-match rate at 1% false-match rate: 56.4% (threshold 0.410)
- True-match rate at 0.1% false-match rate: 43.6%

## Same-person identification (leave-one-out)

- Queries (people with 2+ photos): 178
- Top-1 correct: 111 (62.4%)
- Mean similarity, same person: 0.450 vs different people: 0.161
- A face whose person is absent from the gallery still scores 0.451 (median) against its closest wrong person (OpenCV's stock SFace threshold is 0.363).
- Calibrated match threshold (5% false-match rate): 0.615; at that threshold 47% of true matches are kept

## Do relatives look alike? (same surname, different person)

- Relative pairs: 319, mean similarity 0.235
- Unrelated pairs: 15434, mean similarity 0.186
- AUC (0.5 = no signal, 1.0 = perfect): 0.621

Most alike relatives:

- louise coleman / rob coleman: 0.684
- hattie mitchell / lizzie mitchell: 0.566
- rob coleman / walter coleman: 0.565
- louie lord / olive lord: 0.552
- gracie thompson / nathaniel lord thompson: 0.549
- gracie thompson / margaret thompson: 0.536
- louise coleman / walter coleman: 0.529
- lisbeth lord / sally lord: 0.525
- ivory lord / louie lord: 0.518
- sarah cleaves lord / william lord: 0.492

## Are sitting numbers a reliable clue?

- Pairs of named photos sharing a sitting number: 34; same person in 28 (82%)
- So a shared sitting number is strong evidence, independent of the face model.

## Unlabelled faces

- Unlabelled faces: 2768
- Duplicate scans of a named photo (score >= 0.93) - name recovered: 17
- High confidence: likely same person (0.615 <= score < 0.93): 120
- Medium confidence: possible match (0.410 <= score < 0.615): 1524
- Groups of unidentified photos showing the same person (avg similarity >= 0.615): 446 (409 different photos, 37 copies of one print; 36 with a suggested name)
- Sitting-number hints: 77 (6 where the face also agrees)

Scores are cosine similarity of SFace embeddings. They are leads for a curator to check, not identifications.
