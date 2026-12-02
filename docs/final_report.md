# Identifying Musical Theater Lyricists Using NLP and Stylometry

**Kassidy Flick**  
CSPB 4830 – Natural Language Processing  
*University of Colorado Boulder*  
*December 1, 2026*

**Project Repository:** [GitHub – Musical Theater Lyricist Identification](https://github.com/kflick3r/musical-theater-lyricist-identification)  
(https://github.com/kflick3r/musical-theater-lyricist-identification)

## Abstract

This project explores whether natural language processing techniques can identify musical theater lyricists based on their lyrics and generalize across different musicals. I constructed a dataset of 315 songs from 16 musicals written by four lyricists: Oscar Hammerstein II, Stephen Sondheim, Stephen Schwartz, and Jason Robert Brown. I compared TF-IDF and pretrained BERT embeddings, both using logistic regression, under random song-level and held-out-musical splits. BERT outperformed TF-IDF under both splits, achieving 89.86% accuracy under the random song-level split and 65.22% under the held-out-musical split. However, both approaches experienced a decrease of 24.64 percentage points when tested on unseen musicals. I also examined several misclassified songs and used cosine similarity to explore whether similarities in subject matter and storytelling might help explain BERT's predictions. Overall, the results suggest that identifying a lyricist's writing style is more difficult when the models are tested on songs from unfamiliar musicals.

## 1. Introduction

Coming from a background in music, I was interested in whether a computer could recognize artistic style. Just as a musician might recognize a composer through harmonic, melodic, or rhythmic patterns, an NLP model may be able to recognize a lyricist through patterns in their writing.

One challenge with musical theater lyrics is that songs from the same musical often share characters, themes, vocabulary, and repeated lyrics. A model may learn to recognize individual musicals rather than a lyricist's writing style.

I approached authorship attribution as a multiclass text classification problem with three research questions:

1. Can NLP models accurately identify a lyricist using song lyrics alone?
2. How does TF-IDF compare to pretrained BERT embeddings for lyricist identification?
3. How well do these approaches generalize to musicals not included in training?

## 2. Related Work

Yılmaz and Scheffler (2023) explored song authorship attribution using character embeddings, subword embeddings, and phoneme representations. Their research considered rhyme and pronunciation and found that individual words could strongly influence predictions. Unlike their study, which treated performers as authors, I focused on credited lyricists.

Sapkota et al. (2015) found that character n-grams associated with affixes and punctuation were particularly useful for authorship attribution. This made me consider how much stylistic information exists beyond word choice.

Sari et al. (2018) examined whether authorship attribution models recognize writing style or subject matter. They found that the usefulness of stylistic and content-based features depended on how much the authors' topics varied. This was especially relevant to my project because songs from the same musical often share similar content.

Huang et al. (2025) used pretrained language models for authorship attribution by adapting separate models to individual authors and comparing perplexity. Their research provided another example of how pretrained language models can be used to identify authors.

## 3. Data

### 3.1 Dataset Construction

I manually collected lyrics from AllMusicals, Genius, and official musical theater websites. The final dataset includes four musicals per lyricist.

| Lyricist | Musicals | Total Songs | Held-Out Musical | Test Songs |
|---|---:|---:|---|---:|
| Jason Robert Brown | 4 | 78 | The Last Five Years | 14 |
| Oscar Hammerstein II | 4 | 65 | South Pacific | 15 |
| Stephen Schwartz | 4 | 93 | The Queen of Versailles | 23 |
| Stephen Sondheim | 4 | 79 | Follies | 17 |
| **Total** | **16** | **315** | **4 musicals** | **69** |

*Table 1. Dataset composition and musicals reserved for held-out evaluation.*  

  

Each song was assigned a unique identifier and organized by lyricist and musical. Inventory CSV files document song titles, production years, and lyric sources.

### 3.2 Preprocessing and Exploration

Collecting and cleaning the lyrics proved to be extremely time-consuming. In the end, I was only able to collect four musicals per lyricist before the project deadline. I manually cleaned each song by removing spoken dialogue, stage directions, character labels, and unnecessary formatting. I reviewed lyrics against recordings when necessary and checked for missing, empty, and duplicate songs.

I preserved repeated lyrics because repetition is a natural part of songwriting and may contain stylistic information. I also retained shorter songs rather than imposing a minimum word count.

The final dataset contains 84,010 words, averaging 266.7 words per song. Song lengths range from 22 to 1,561 words. Brown has the highest median song length, while Sondheim has several particularly long songs.

Due to copyright considerations, the raw and processed lyrics are excluded from my public GitHub repository. However, the inventory CSV files, saved BERT embeddings, and analysis code are available.

## 4. Methodology

Both approaches used scikit-learn's logistic regression classifier with a maximum of 1,000 iterations. Using the same classifier allowed me to focus on the differences between TF-IDF and BERT.

### 4.1 TF-IDF

I used scikit-learn's `TfidfVectorizer` with the following settings:

- Lowercase conversion
- Unigrams, bigrams, and trigrams
- Minimum document frequency of two
- No stop word removal
- Minimum token length of one character
- Sublinear term frequency scaling

I retained common words because they may provide information about an author's writing habits. Sublinear scaling reduced the influence of highly repeated lyrics.

For each split, the vectorizer was fitted only on the training data and then used to transform the test data. This produced 12,264 features for the random song-level split and 12,987 for the held-out-musical split.

### 4.2 Pretrained BERT Embeddings

I used `bert-base-uncased` through Hugging Face Transformers and PyTorch to generate contextual embeddings (Devlin et al., 2019).

Since BERT has a maximum input length of 512 tokens, I used chunking rather than truncating longer songs:

1. Tokenize the complete song.
2. Divide the tokens into non-overlapping chunks of up to 510 tokens, leaving room for `[CLS]` and `[SEP]`.
3. Pass each chunk through BERT.
4. Extract the final hidden-state representations, excluding special tokens.
5. Apply mean pooling within each chunk.
6. Combine the chunk embeddings using a token-count-weighted average.

This produced a single 768-dimensional vector for each song. BERT's pretrained parameters remained fixed throughout the experiments.

One limitation of this approach is that BERT processes each chunk independently, so contextual relationships between tokens in different chunks are not directly captured.

### 4.3 Experimental Design

I evaluated both approaches using two splitting strategies:

- **Random song-level split:** Songs were randomly assigned to training and testing sets, stratified by lyricist. Songs from the same musical could appear in both sets.
- **Held-out-musical split:** One musical per lyricist was randomly selected for testing (Table 1). The remaining three musicals per lyricist were used for training, with no musical overlap between the sets.

Both strategies used 246 training songs and 69 testing songs, with a random seed of 42. TF-IDF and BERT used identical partitions within each strategy.

I evaluated performance using accuracy, precision, recall, F1-score, and confusion matrices. Accuracy and macro F1 were the primary metrics, with macro F1 giving equal weight to each lyricist regardless of their class size.

## 5. Results

### 5.1 Classification Performance

| Representation | Evaluation | Accuracy | Macro F1 |
|---|---|---:|---:|
| TF-IDF | Random song-level | 69.57% | 0.7020 |
| BERT | Random song-level | **89.86%** | **0.9025** |
| TF-IDF | Held-out musical | 44.93% | 0.3768 |
| BERT | Held-out musical | **65.22%** | **0.6694** |

*Table 2. Classification performance across all four experiments.*  

  

BERT outperformed TF-IDF in both accuracy and macro F1. Interestingly, BERT correctly classified 14 more songs than TF-IDF under both splits, which was an improvement of 20.29 percentage points.

Both approaches also correctly classified 17 fewer songs under held-out-musical evaluation, resulting in an identical accuracy decrease of 24.64 percentage points. Although BERT improved overall performance, it did not reduce this cross-musical generalization gap.

### 5.2 Confusion Matrix Analysis

![Confusion Matrix Comparison](../results/combined_confusion_matrices.png)

*Figure 1. Confusion matrices across all four experiments.*  

  

Under the random song-level split, TF-IDF frequently misclassified songs from other lyricists as Stephen Schwartz. BERT reduced these errors.

The held-out-musical results showed some interesting differences:

- **Hammerstein:** Correct predictions increased from 2/15 with TF-IDF to 14/15 with BERT.
- **Sondheim:** Correct predictions increased from 2/17 to 9/17.
- **Schwartz:** Correct predictions decreased from 13/23 to 9/23. BERT attributed 13 songs from *The Queen of Versailles* to Jason Robert Brown.

BERT improved overall accuracy but did not improve performance for every lyricist.

## 6. Discussion

### 6.1 Interpretation of Results

I expected BERT to outperform TF-IDF, but I was surprised that both approaches experienced the same decrease in accuracy on unseen musicals.

A lyricist may write differently depending on the characters, setting, and story of a musical. Recurring phrases and lyrical reprises may also make songs from the same show easier to recognize. This relates to the distinction between topic and writing style explored by Sari et al. (2018).

If I had only conducted the random song-level experiments, I might have concluded that BERT could identify lyricists with nearly 90% accuracy. Testing on unfamiliar musicals showed that the task was more difficult.

### 6.2 Qualitative Error Analysis

I wanted to understand why BERT misclassified so many songs from *The Queen of Versailles* as Jason Robert Brown. After reviewing several of the songs, I identified three that reminded me of songs from Brown's *Songs for a New World*.

I then calculated cosine similarity between their BERT embeddings and those of all 64 Brown training songs.

| Schwartz Song | Brown Song | Similarity | Rank |
|---|---|---:|---:|
| Little Houses | Stars and the Moon | 0.9008 | 7/64 |
| The Ballad of the Timeshare King | King of the World | 0.8820 | 12/64 |
| Each and Every Day | Christmas Lullaby | 0.8702 | 18/64 |

*Table 3. Cosine similarity of song comparisons identified before calculating similarity scores.*  

  

All three Brown songs I identified ranked within the top 30% of Brown's training songs for their respective comparisons. Several of the higher-ranking matches also made sense to me.

*Little Houses* reminded me of *Stars and the Moon* because both explore wanting more out of life before realizing that a simpler life may be more fulfilling. The two highest-ranking Brown songs, *I'm Not Afraid of Anything* and *How Can I Call This Home?*, also made sense. While these songs tell different stories, they explore similar themes of personal aspirations, changing priorities, happiness, and belonging.

*The Ballad of the Timeshare King* reminded me of *King of the World*, but I also recognized similarities to *The Steam Train* and *Big News!*, which ranked higher. These songs explore ambition, success, and the desire for recognition. I also noticed similarities in the use of humor, exaggeration, and larger-than-life characters.

I connected *Each and Every Day* to *Christmas Lullaby* because both explore motherhood and how having a child can change someone's sense of identity and purpose. The highest-ranking Brown song, *I'd Give It All for You*, also made sense because of its themes of love and devotion.

After seeing these results, I was curious whether the songs shared similar characteristics with Schwartz's other work. I expanded the comparison to include Schwartz's 70 training songs. Brown still had the closest individual match for each of the three songs, but Schwartz had an equal or greater number of songs among the ten closest matches.

Several of the Schwartz matches were particularly interesting. The way the Wizard describes himself in *Wonderful* and the way the people of Oz describe him in *One Short Day* reminded me of how David Siegel is portrayed in *The Ballad of the Timeshare King*. These songs share themes of power, reputation, success, and self-promotion.

Similarly, I recognized emotional similarities between *Each and Every Day* and its two closest Schwartz matches, *As Long As You're Mine* and *For Good*. While *As Long As You're Mine* focuses on a romantic relationship, *For Good* focuses on friendship, and *Each and Every Day* focuses on a parent's love for a child, all three express the importance of another person in someone's life.

I wanted to see whether this pattern extended beyond the three songs I selected. I calculated cosine similarity between all 23 songs from *The Queen of Versailles* and the combined 134 Brown and Schwartz training songs. I then compared the lyricist of each song's closest match with the classifier's prediction.

| Predicted Lyricist | Closest to Brown | Closest to Schwartz | Total |
|---|---:|---:|---:|
| Jason Robert Brown | 8 | 5 | 13 |
| Oscar Hammerstein II | 0 | 0 | 0 |
| Stephen Schwartz | 1 | 8 | 9 |
| Stephen Sondheim | 0 | 1 | 1 |
| **Total** | **9** | **14** | **23** |

*Table 4. Classifier predictions compared with the lyricist of each song's closest match among Brown and Schwartz training songs.*  

  

Eight of the nine correctly classified songs were most similar to a Schwartz song. Interestingly, eight of the thirteen songs incorrectly classified as Brown were most similar to a Brown song. While this suggests a relationship between embedding similarity and classification, it does not fully explain the model's predictions.

What I found most interesting throughout this analysis was how easily I could recognize similarities to both lyricists in the same song. This made me question whether BERT was picking up on a lyricist's writing style or the themes, emotions, and stories expressed in their lyrics.

Ultimately, this error analysis relied partly on my own interpretation of the lyrics, and cosine similarity comparisons were limited to Brown and Schwartz. These comparisons cannot determine exactly why the classifier made particular predictions.

### 6.3 Limitations

- Although the dataset contained 315 songs, they only came from 16 musicals.
- I tested only one combination of held-out musicals. Different combinations and class distributions could produce different results, so I cannot conclude that the identical accuracy decreases mean both approaches generalize equally well.
- The musicals span different historical periods, and changes in language over time could influence predictions independently of writing style.
- Mean pooling may have lost information about lyrical structure.
- Neither approach explicitly modeled features such as rhyme, meter, or pronunciation.

## 7. Conclusion and Future Work

BERT performed better than TF-IDF, but both approaches struggled more when tested on unfamiliar musicals. The results suggest that the models may be learning a combination of a lyricist's writing style and the content of individual musicals.

If I were to continue this project, I would collect more musicals per lyricist, use musical-level cross-validation, explore stylometric features such as rhyme and meter, and experiment with fine-tuning BERT.

I especially enjoyed comparing my own perceptions of similarities between songs with their BERT embeddings. This project gave me an opportunity to combine my background in music with what I have learned in NLP.

<div style="break-before: page;"></div>

## 8. References

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In J. Burstein, C. Doran, & T. Solorio (Eds.), *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)* (pp. 4171–4186). Association for Computational Linguistics. https://doi.org/10.18653/v1/N19-1423

Huang, W., Murakami, A., & Grieve, J. (2025). Attributing authorship via the perplexity of authorial language models. *PLOS ONE, 20*(7), Article e0327081. https://doi.org/10.1371/journal.pone.0327081

Sapkota, U., Bethard, S., Montes, M., & Solorio, T. (2015). Not all character n-grams are created equal: A study in authorship attribution. In R. Mihalcea, J. Chai, & A. Sarkar (Eds.), *Proceedings of the 2015 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (pp. 93–102). Association for Computational Linguistics. https://doi.org/10.3115/v1/N15-1010

Sari, Y., Stevenson, M., & Vlachos, A. (2018). Topic or style? Exploring the most useful features for authorship attribution. In E. M. Bender, L. Derczynski, & P. Isabelle (Eds.), *Proceedings of the 27th International Conference on Computational Linguistics* (pp. 343–353). Association for Computational Linguistics. https://aclanthology.org/C18-1029/

Yılmaz, T., & Scheffler, T. (2023). Song authorship attribution: A lyrics and rhyme based approach. *International Journal of Digital Humanities, 5*, 29–44. https://doi.org/10.1007/s42803-022-00050-x