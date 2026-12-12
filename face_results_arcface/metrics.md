# Face matching metrics - ArcFace (ResNet-50)

- Faces detected: 3262
- Labelled gallery faces (one named person per photo): 329 covering 213 people and 111 families

## Same-person verification (is this pair the same person?)

- Pairs of named photos: 204 same-person, 37745 different
- ROC AUC: 0.825   Equal error rate: 25.0%
- True-match rate at 1% false-match rate: 62.7% (threshold 0.273)
- True-match rate at 0.1% false-match rate: 59.3%

## Same-person identification (leave-one-out)

- Queries (people with 2+ photos): 178
- Top-1 correct: 114 (64.0%)
- Mean similarity, same person: 0.426 vs different people: 0.043
- A face whose person is absent from the gallery still scores 0.289 (median) against its closest wrong person (OpenCV's stock SFace threshold is 0.363).
- Calibrated match threshold (5% false-match rate): 0.531; at that threshold 56% of true matches are kept

## Do relatives look alike? (same surname, different person)

- Relative pairs: 319, mean similarity 0.094
- Unrelated pairs: 15434, mean similarity 0.051
- AUC (0.5 = no signal, 1.0 = perfect): 0.616

Most alike relatives:

- louise coleman / rob coleman: 0.531
- rob coleman / walter coleman: 0.484
- louise coleman / walter coleman: 0.464
- sarah cleaves lord / william lord: 0.454
- gracie thompson / margaret thompson: 0.420
- gracie thompson / nathaniel lord thompson: 0.409
- lisbeth lord / sally lord: 0.372
- julia maria bourne / lizzie bourne: 0.364
- ivory lord / louie lord: 0.342
- louie lord / olive lord: 0.337

## Are sitting numbers a reliable clue?

- Pairs of named photos sharing a sitting number: 34; same person in 28 (82%)
- So a shared sitting number is strong evidence, independent of the face model.

## Unlabelled faces

- Unlabelled faces: 2768
- Duplicate scans of a named photo (score >= 0.93) - name recovered: 19
- High confidence: likely same person (0.531 <= score < 0.93): 137
- Medium confidence: possible match (0.273 <= score < 0.531): 1341
- Groups of unidentified photos showing the same person (avg similarity >= 0.531): 464 (418 different photos, 46 copies of one print; 30 with a suggested name)
- Sitting-number hints: 77 (5 where the face also agrees)

Scores are cosine similarity of ArcFace (ResNet-50) embeddings. They are leads for a curator to check, not identifications.
