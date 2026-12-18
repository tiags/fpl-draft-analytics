def enrich_and_export(board, all_boards, LAST_GW, output_path="weekly_board_enriched.csv"):
    enriched = board.copy()
    for flags in all_boards:
        enriched = enriched.merge(flags, on="player_id", how="left")

    enriched["mins_per_gw"] = enriched["minutes"] / LAST_GW

    enriched = enriched.rename(columns={
        "current_x_fpl_p90": "x_fpl_p90",   # what the HTML expects
        "defensive_contribution_per_90": "defcon_p90",
        "expected_goal_involvements_per_90": "xgi_p90"
    })

    print(enriched.columns.tolist())

    enriched.to_csv(output_path, index=False, encoding="utf-8-sig")
    return enriched
