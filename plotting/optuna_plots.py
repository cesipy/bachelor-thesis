import optuna

study = optuna.load_study(
    study_name="multi_task_study_20251004-131802",
    storage="sqlite:///multi_task_optim.db"
)

# Obj 1 - Task 1 Accuracy
fig = optuna.visualization.plot_parallel_coordinate(
    study,
    target=lambda t: -t.values[0],  # Negate so higher accuracy = lower number = darker blue
)
fig.update_traces(line=dict(colorscale="Blues"))
fig.update_layout(title="Hateful Memes Acc")
fig.write_html("parallel_coordinates_task_hm.html")

# Obj 2 - Task 2 Accuracy
fig = optuna.visualization.plot_parallel_coordinate(
    study,
    target=lambda t: -t.values[1],
)
fig.update_traces(line=dict(colorscale="Blues"))
fig.update_layout(title="MM-IMDB Acc")
fig.write_html("parallel_coordinates_task_mm-imdb.html")