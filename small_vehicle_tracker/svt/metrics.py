def write_mot_file(path, results, observed_only=False):
    with open(path, "w") as handle:
        for frame in sorted(results):
            for item in sorted(results[frame], key=lambda o: o.track_id):
                if observed_only and not item.observed:
                    continue
                x1, y1, x2, y2 = item.box
                handle.write(
                    f"{frame + 1},{item.track_id},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{item.score:.3f},-1,-1,-1\n"
                )
