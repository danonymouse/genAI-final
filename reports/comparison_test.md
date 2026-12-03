# Comparison: test split

## Detection (gold = native-speaker labels; overlap matching)

| system | lang | gold | flagged | precision | recall | F1 |
|---|---|---|---|---|---|---|
| LLM alone (no phrase notes) | ko | 10 | 69 | 0.14 | 1.00 | 0.25 |
| LLM alone (no phrase notes) | zh | 14 | 67 | 0.21 | 1.00 | 0.35 |
| ours (lexicon+novelty+llm) | ko | 10 | 22 | 0.32 | 0.70 | 0.44 |
| ours (lexicon+novelty+llm) | zh | 14 | 20 | 0.20 | 0.29 | 0.24 |

## Example lines (gold has a hard phrase)

| line | translation app | LLM alone | ours |
|---|---|---|---|
| 끼리끼리 로드 | "Kiri-kiri" (Birds of a Feather) Road! | A road named 'For Us' (or 'Among Ourselves') | Road named 'Kkiri-kkiri' (Clique-Clique) |
| 웬일이니 | Oh my goodness! | What's going on? | What's going on? |
| 우산을 쓰지 않고는 못 베기는 날씨긴 해 | It’s definitely the kind of weather where you just can’t survive without an umbrella. | It's truly a day when you can't get anything done without an umbrella. | It's truly a day when you can't get anything done without an umbrella. |
| 사람 지이인짜 많다 | There are just sooooo many people here! | There are so many people here. | There are so many people here. |
| 나같이 가방끈 짧은 애들은 | For someone like me—who didn’t exactly finish a lot of schooling— | People like me, whose families haven't been in Korea for long (or who come from humble backgrounds), | People like me, who come from humble backgrounds, |
| 이거 졸귀탱인데? | Isn’t this just adorable? | Is this 'Jolgu-tang' (a specific spicy rice cake dish)? | Is this 'Jolgu-tang' (awesome)? |
| 이거  동심파괸디? | Wait, isn’t this a bit of a "childhood-ruining" moment? | Is this the 'concentric-circle-cutting' thing? | Is this the 'Dongsim-pagun-di' thing? |
| 뭐 찍먹부먹 같은거야? | Is this like the whole "dip it vs. pour the sauce over it" debate? | Is this something like 'jeok-meok-bu-meok'? | Is this just a random thing? |

All lines: `reports/comparison_test.csv`.
