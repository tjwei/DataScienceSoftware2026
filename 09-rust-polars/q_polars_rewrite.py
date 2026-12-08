answer_pl = (plays.filter((pl.col("seconds") >= 30) & (pl.col("ts").dt.hour() >= 18))
                  .group_by("device")
                  .agg(pl.col("seconds").mean())
                  .sort("device"))
print(answer_pl)
print("same as pandas:",
      answer_pl["device"].to_list() == answer_pd.index.to_list()
      and np.allclose(answer_pl["seconds"].to_numpy(), answer_pd.to_numpy()))
