# Tennis action variety training set v2

The 112 rows are new training events from V006–V008. Each row contains two same-match player references and three chronological event frames. Scoreboards were visually transcribed from the middle image. Action, actor and consequence labels come from the project annotations. This set deliberately samples rare strokes, so its frequencies differ from live match play. The included validation_vertex_v2.jsonl contains 23 held-out V009 examples. Its image URIs use the same v2 asset prefix.

Stage the included assets directory under gs://vlm_training_sportsdetection/v2/ and use train_vertex_v2.jsonl as the training manifest. example_index_v2.csv maps each record to the source event. action_counts_v2.csv compares this set with the previous 68-example training set.
