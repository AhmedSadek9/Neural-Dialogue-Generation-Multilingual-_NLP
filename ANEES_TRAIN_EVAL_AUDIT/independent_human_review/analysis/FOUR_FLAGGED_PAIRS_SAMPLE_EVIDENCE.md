# Human-flagged full-equivalence candidates: retained-sample evidence

AI-assisted follow-up observations are provisional; retain the human labels unchanged. No final adjudication is claimed.

## BLIND_011 / SUF_0142
Human: full_conversation_equivalent (high); later AI: similar_topic
Both dialogues express dislike of small spaces and recount recently being trapped in a scary elevator incident.
Strong near-paraphrase candidate: shared elevator incident, recent-event question and fear response; opening and concrete incident details differ. Full equivalence disputed, not ruled out.

### Side A: en_train_20630 (train)

```json
{"sample_id": "en_train_20630_turn_1", "conversation_id": "en_train_20630", "language": "en", "split": "train", "context": [], "input": "I do not like being in small spaces.", "response": "Me neither. I get very tense at those times. Were you in one recently?", "target_turn_index": 1}
```

```json
{"sample_id": "en_train_20630_turn_2", "conversation_id": "en_train_20630", "language": "en", "split": "train", "context": ["I do not like being in small spaces."], "input": "Me neither. I get very tense at those times. Were you in one recently?", "response": "Yes, I was trapped in an elevator.", "target_turn_index": 2}
```

```json
{"sample_id": "en_train_20630_turn_3", "conversation_id": "en_train_20630", "language": "en", "split": "train", "context": ["I do not like being in small spaces.", "Me neither. I get very tense at those times. Were you in one recently?"], "input": "Yes, I was trapped in an elevator.", "response": "Oh no that's horrible. I bet that was a scary experience.", "target_turn_index": 3}
```

### Side B: ar_valid_4126 (validation)

```json
{"sample_id": "ar_valid_4126_turn_1", "conversation_id": "ar_valid_4126", "language": "ar", "split": "validation", "context": [], "input": "أنا متأكد من أن الجميع خائف من أن يكون محاصراً في مصعد وأستطيع أن أؤكد أنها صدمة كبيرة", "response": "يا إلهي، هل حدث لك مؤخراً؟", "target_turn_index": 1}
```

```json
{"sample_id": "ar_valid_4126_turn_2", "conversation_id": "ar_valid_4126", "language": "ar", "split": "validation", "context": ["أنا متأكد من أن الجميع خائف من أن يكون محاصراً في مصعد وأستطيع أن أؤكد أنها صدمة كبيرة"], "input": "يا إلهي، هل حدث لك مؤخراً؟", "response": "نعم فقط قبل أسبوعين المصعد توقف و الأنوار انطفأت و يجب أن أعترف أني صرخت", "target_turn_index": 2}
```

```json
{"sample_id": "ar_valid_4126_turn_3", "conversation_id": "ar_valid_4126", "language": "ar", "split": "validation", "context": ["أنا متأكد من أن الجميع خائف من أن يكون محاصراً في مصعد وأستطيع أن أؤكد أنها صدمة كبيرة", "يا إلهي، هل حدث لك مؤخراً؟"], "input": "نعم فقط قبل أسبوعين المصعد توقف و الأنوار انطفأت و يجب أن أعترف أني صرخت", "response": "هذا يبدو مرعباً لابد أنه كان كابوساً بالنسبة لك", "target_turn_index": 3}
```

## BLIND_014 / SUF_0169
Human: full_conversation_equivalent (high); later AI: similar_topic
Both dialogues center on an upcoming World of Warcraft expansion and the other speaker never having played the game.
Strong near-paraphrase candidate: same game expansion and four-turn flow; playing now versus anticipation of Monday and additional details differ. Full equivalence disputed, not ruled out.

### Side A: en_train_23828 (train)

```json
{"sample_id": "en_train_23828_turn_1", "conversation_id": "en_train_23828", "language": "en", "split": "train", "context": [], "input": "I'm playing the new WoW xpac :D.", "response": "What is that?", "target_turn_index": 1}
```

```json
{"sample_id": "en_train_23828_turn_2", "conversation_id": "en_train_23828", "language": "en", "split": "train", "context": ["I'm playing the new WoW xpac :D."], "input": "What is that?", "response": "World of warcraft.", "target_turn_index": 2}
```

```json
{"sample_id": "en_train_23828_turn_3", "conversation_id": "en_train_23828", "language": "en", "split": "train", "context": ["I'm playing the new WoW xpac :D.", "What is that?"], "input": "World of warcraft.", "response": "Oh nice, I never got into those games.", "target_turn_index": 3}
```

### Side B: ar_valid_4270 (test)

```json
{"sample_id": "ar_valid_4270_turn_1", "conversation_id": "ar_valid_4270", "language": "ar", "split": "test", "context": [], "input": "لعبتي المفضلة لديها توسع يوم الاثنين، لا أستطيع الانتظار.", "response": "أي لعبة؟", "target_turn_index": 1}
```

```json
{"sample_id": "ar_valid_4270_turn_2", "conversation_id": "ar_valid_4270", "language": "ar", "split": "test", "context": ["لعبتي المفضلة لديها توسع يوم الاثنين، لا أستطيع الانتظار."], "input": "أي لعبة؟", "response": "ورلد للعربات الحربية، لقد كان المفضل لدي لسنوات.", "target_turn_index": 2}
```

```json
{"sample_id": "ar_valid_4270_turn_3", "conversation_id": "ar_valid_4270", "language": "ar", "split": "test", "context": ["لعبتي المفضلة لديها توسع يوم الاثنين، لا أستطيع الانتظار.", "أي لعبة؟"], "input": "ورلد للعربات الحربية، لقد كان المفضل لدي لسنوات.", "response": "رائع، لقد سمعت عنه ولكن لم ألعب أبداً، أنا لست بارعاً في الألعاب.", "target_turn_index": 3}
```

## BLIND_021 / SUF_0171
Human: full_conversation_equivalent (high); later AI: similar_topic
Both conversations express deep affection for a wife, note being together for around five years, and end with warm wishes for their relationship.
Shared wife appreciation and duration Q&A (married over five years versus together five years); reasons and closing differ. Possible partial Q&A / paraphrase overlap; full equivalence disputed.

### Side A: en_valid_2454 (test)

```json
{"sample_id": "en_valid_2454_turn_1", "conversation_id": "en_valid_2454", "language": "en", "split": "test", "context": [], "input": "I love my wife because she's loyal and she always takes care of me.", "response": "Thats a wonderful thing how long have you been married?", "target_turn_index": 1}
```

```json
{"sample_id": "en_valid_2454_turn_2", "conversation_id": "en_valid_2454", "language": "en", "split": "test", "context": ["I love my wife because she's loyal and she always takes care of me."], "input": "Thats a wonderful thing how long have you been married?", "response": "For over 5 years now.", "target_turn_index": 2}
```

```json
{"sample_id": "en_valid_2454_turn_3", "conversation_id": "en_valid_2454", "language": "en", "split": "test", "context": ["I love my wife because she's loyal and she always takes care of me.", "Thats a wonderful thing how long have you been married?"], "input": "For over 5 years now.", "response": "Very nice its always good to find a faithful and loving woman.", "target_turn_index": 3}
```

### Side B: ar_train_16652 (train)

```json
{"sample_id": "ar_train_16652_turn_1", "conversation_id": "ar_train_16652", "language": "ar", "split": "train", "context": [], "input": "عندما أرى زوجتي أنا سعيدة جداً إنها كل ما يمكن أن أريده في الحياة", "response": "إنها فتاة محظوظة منذ متى وأنتما معاً؟", "target_turn_index": 1}
```

```json
{"sample_id": "ar_train_16652_turn_2", "conversation_id": "ar_train_16652", "language": "ar", "split": "train", "context": ["عندما أرى زوجتي أنا سعيدة جداً إنها كل ما يمكن أن أريده في الحياة"], "input": "إنها فتاة محظوظة منذ متى وأنتما معاً؟", "response": "خمس سنوات، وآمل للباقي في حياتي.", "target_turn_index": 2}
```

```json
{"sample_id": "ar_train_16652_turn_3", "conversation_id": "ar_train_16652", "language": "ar", "split": "train", "context": ["عندما أرى زوجتي أنا سعيدة جداً إنها كل ما يمكن أن أريده في الحياة", "إنها فتاة محظوظة منذ متى وأنتما معاً؟"], "input": "خمس سنوات، وآمل للباقي في حياتي.", "response": "أتمنى لكما الأفضل!", "target_turn_index": 3}
```

## BLIND_031 / SUF_0272
Human: full_conversation_equivalent (medium); later AI: similar_topic
Both share the same core dialogue about a son graduating from high school and heading to college with good luck, though B adds scholarship and Computer Science details.
Shared graduation and college topic; second turn asks pride versus field of study, response adds scholarship/Computer Science. Full equivalence disputed; medium human confidence.

### Side A: ar_train_23029 (train)

```json
{"sample_id": "ar_train_23029_turn_1", "conversation_id": "ar_train_23029", "language": "ar", "split": "train", "context": [], "input": "طفلي الوحيد تخرج للتو من المدرسة الثانوية", "response": "-أراهن أنك كنت فخوراً حقاً؟", "target_turn_index": 1}
```

```json
{"sample_id": "ar_train_23029_turn_2", "conversation_id": "ar_train_23029", "language": "ar", "split": "train", "context": ["طفلي الوحيد تخرج للتو من المدرسة الثانوية"], "input": "-أراهن أنك كنت فخوراً حقاً؟", "response": "أجل، والآن هو ذاهب إلى الجامعة ليفعل أشياء عظيمة!", "target_turn_index": 2}
```

```json
{"sample_id": "ar_train_23029_turn_3", "conversation_id": "ar_train_23029", "language": "ar", "split": "train", "context": ["طفلي الوحيد تخرج للتو من المدرسة الثانوية", "-أراهن أنك كنت فخوراً حقاً؟"], "input": "أجل، والآن هو ذاهب إلى الجامعة ليفعل أشياء عظيمة!", "response": "أنا متأكد من أنه سيفعل حظاً موفقاً له", "target_turn_index": 3}
```

### Side B: en_valid_3845 (validation)

```json
{"sample_id": "en_valid_3845_turn_1", "conversation_id": "en_valid_3845", "language": "en", "split": "validation", "context": [], "input": "My son just graduated from high school! He has worked so hard, And he even earned a scholarship.", "response": "Congratulations to you both! What's he going to study in college?", "target_turn_index": 1}
```

```json
{"sample_id": "en_valid_3845_turn_2", "conversation_id": "en_valid_3845", "language": "en", "split": "validation", "context": ["My son just graduated from high school! He has worked so hard, And he even earned a scholarship."], "input": "Congratulations to you both! What's he going to study in college?", "response": "Thank you! He is going to study Computer Science!", "target_turn_index": 2}
```

```json
{"sample_id": "en_valid_3845_turn_3", "conversation_id": "en_valid_3845", "language": "en", "split": "validation", "context": ["My son just graduated from high school! He has worked so hard, And he even earned a scholarship.", "Congratulations to you both! What's he going to study in college?"], "input": "Thank you! He is going to study Computer Science!", "response": "That's a great degree for the future and getting a job. Good luck to him.", "target_turn_index": 3}
```
