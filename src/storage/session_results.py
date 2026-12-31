"""Anonymous session metadata, garment aggregates and structured exports."""

import csv
import json
from collections import Counter
from pathlib import Path
from uuid import uuid4

from src.core.exceptions import StorageError
from src.core.schemas import ConfirmedPerson, FrameData, TrackedPerson


class SessionResults:
    """Retain metadata only, with one selected fashion observation per anonymous ID."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.session_id = uuid4().hex
        self.people: dict[int, dict] = {}

    def observe(self, frame: FrameData, tracks: list[TrackedPerson]) -> None:
        """Record each tracked identity once per source frame."""
        for track in tracks:
            if track.frame_id != frame.frame_id or track.timestamp != frame.timestamp:
                raise StorageError("Tracked observation does not match the delivered frame.")
            person = self.people.setdefault(
                track.person_id,
                {
                    "person_id": track.person_id,
                    "first_frame": frame.frame_id,
                    "first_timestamp": frame.timestamp,
                    "last_frame": -1,
                    "last_timestamp": None,
                    "observations": 0,
                    "track_ids": [],
                    "confirmation": None,
                    "fashion": None,
                    "artifacts": None,
                },
            )
            if frame.frame_id <= person["last_frame"]:
                raise StorageError("Anonymous observations must be unique and ordered.")
            person["last_frame"] = frame.frame_id
            person["last_timestamp"] = frame.timestamp
            person["observations"] += 1
            if track.track_id not in person["track_ids"]:
                person["track_ids"].append(track.track_id)

    def confirm(
        self, person: ConfirmedPerson, frame: FrameData, tracks: list[TrackedPerson]
    ) -> None:
        """Keep selected source metadata and the separate confirmation trigger frame."""
        record = self.people.get(person.person_id)
        current = next((track for track in tracks if track.person_id == person.person_id), None)
        if (
            record is None
            or current is None
            or record["confirmation"] is not None
            or not 1 <= person.confirmed_frames <= record["observations"]
            or not record["first_frame"] <= person.frame_id <= frame.frame_id
            or not record["first_timestamp"] <= person.timestamp <= frame.timestamp
            or (
                person.frame_id == frame.frame_id
                and (person.bbox != current.bbox or person.timestamp != current.timestamp)
            )
        ):
            raise StorageError("Confirmation does not match the anonymous source observation.")
        record["confirmation"] = {
            "frame_id": person.frame_id,
            "timestamp": person.timestamp,
            "bbox": list(person.bbox),
            "confirmed_frames": person.confirmed_frames,
            "confirmation_frame_id": frame.frame_id,
        }

    def analyze(self, result: dict) -> None:
        """Associate a committed fashion record with its previously confirmed source."""
        self.record_artifacts(result)
        self.people[result["person_id"]]["fashion"] = result

    def record_artifacts(self, result: dict) -> None:
        """Index a committed observation, including confirmations without fashion analysis."""
        person = self.people[result["person_id"]]
        source = person["confirmation"]
        if (
            source is None
            or result["session_id"] != self.session_id
            or person["artifacts"] is not None
            or any(
                result[key] != source[key]
                for key in ("frame_id", "timestamp", "bbox", "confirmation_frame_id")
            )
        ):
            raise StorageError("Artifact metadata is not aligned with the confirmed source.")
        person["artifacts"] = result["artifacts"]

    def aggregates(self) -> dict:
        """Count present categories once per analyzed identity and colors per garment/person."""
        analyzed = [person for person in self.people.values() if person["fashion"] is not None]
        category_stats = {}
        garment_colors: Counter[str] = Counter()
        person_colors: Counter[str] = Counter()
        for person in analyzed:
            colors = set()
            for category in person["fashion"]["categories"]:
                if not category["garment"]:
                    continue
                stat = category_stats.setdefault(
                    category["label"],
                    {
                        "predicted_people": 0,
                        "present_people": 0,
                        "coverage_sum": 0.0,
                        "colors": Counter(),
                    },
                )
                stat["predicted_people"] += 1
                if category["present"]:
                    stat["present_people"] += 1
                    stat["coverage_sum"] += category["coverage"]
                    color = category["color"] or "unknown"
                    stat["colors"][color] += 1
                    garment_colors[color] += 1
                    colors.add(color)
            person_colors.update(colors)
        denominator = len(analyzed)
        categories = {}
        for label, stat in sorted(category_stats.items()):
            count = stat["present_people"]
            categories[label] = {
                "predicted_people": stat["predicted_people"],
                "present_people": count,
                "analyzed_people": denominator,
                "prevalence": count / denominator,
                "mean_coverage_present": stat["coverage_sum"] / count if count else None,
                "color_counts": dict(sorted(stat["colors"].items())),
            }
        return {
            "tracked_people": len(self.people),
            "confirmed_people": sum(p["confirmation"] is not None for p in self.people.values()),
            "analyzed_people": denominator,
            "present_garments": sum(garment_colors.values()),
            "categories": categories,
            "garment_color_counts": dict(sorted(garment_colors.items())),
            "person_color_counts": dict(sorted(person_colors.items())),
        }

    def export(self, state: str, processed_frames: int) -> dict:
        """Write versioned JSON and normalized CSVs, removing incomplete output on error."""
        people = [self.people[key] for key in sorted(self.people)]
        aggregate = self.aggregates()
        document = {
            "schema_version": 1,
            "session_id": self.session_id,
            "state": state,
            "processed_frames": processed_frames,
            "persons": people,
            "aggregates": aggregate,
            "artifact_index": {
                str(person["person_id"]): {
                    str(person["confirmation"]["frame_id"]): person["artifacts"]["metadata"]
                }
                for person in people
                if person["artifacts"] is not None
            },
        }
        persons = []
        categories = []
        for person in people:
            source = person["confirmation"] or {}
            fashion = person["fashion"] or {}
            artifacts = person["artifacts"] or {}
            persons.append(
                {
                    "session_id": self.session_id,
                    "person_id": person["person_id"],
                    "first_frame": person["first_frame"],
                    "first_timestamp": person["first_timestamp"],
                    "last_frame": person["last_frame"],
                    "last_timestamp": person["last_timestamp"],
                    "observations": person["observations"],
                    "track_ids": json.dumps(person["track_ids"]),
                    "source_frame": source.get("frame_id"),
                    "source_timestamp": source.get("timestamp"),
                    "source_bbox": json.dumps(source["bbox"]) if source else None,
                    "confirmation_frame": source.get("confirmation_frame_id"),
                    "confirmed_frames": source.get("confirmed_frames"),
                    "analyzed": bool(fashion),
                    "source_image": artifacts.get("source_image"),
                    "overlay_image": artifacts.get("overlay_image"),
                }
            )
            for category in fashion.get("categories", []):
                categories.append(
                    {
                        "session_id": self.session_id,
                        "person_id": person["person_id"],
                        "source_frame": source["frame_id"],
                        **category,
                    }
                )
        rows = []
        for label, stat in aggregate["categories"].items():
            rows.append(
                {
                    "kind": "category",
                    "category": label,
                    "count": stat["present_people"],
                    "denominator": aggregate["analyzed_people"],
                    "ratio": stat["prevalence"],
                    "mean_coverage_present": stat["mean_coverage_present"],
                }
            )
            for color, count in stat["color_counts"].items():
                rows.append(
                    {
                        "kind": "category_color",
                        "category": label,
                        "color": color,
                        "count": count,
                        "denominator": stat["present_people"],
                        "ratio": count / stat["present_people"],
                    }
                )
        for kind, counts, denominator in (
            ("garment_color", aggregate["garment_color_counts"], aggregate["present_garments"]),
            ("person_color", aggregate["person_color_counts"], aggregate["analyzed_people"]),
        ):
            for color, count in counts.items():
                rows.append(
                    {
                        "kind": kind,
                        "color": color,
                        "count": count,
                        "denominator": denominator,
                        "ratio": count / denominator,
                    }
                )
        for row in rows:
            row["session_id"] = self.session_id
        files = {
            "persons_json": "persons.json",
            "persons_csv": "persons.csv",
            "categories_csv": "categories.csv",
            "aggregates_csv": "aggregates.csv",
        }
        written = []
        try:
            path = self.root / files["persons_json"]
            with path.open("x", encoding="utf-8") as stream:
                written.append(path)
                json.dump(document, stream, indent=2, allow_nan=False, ensure_ascii=False)
            for name, fields, data in (
                (
                    "persons_csv",
                    (
                        "session_id",
                        "person_id",
                        "first_frame",
                        "first_timestamp",
                        "last_frame",
                        "last_timestamp",
                        "observations",
                        "track_ids",
                        "source_frame",
                        "source_timestamp",
                        "source_bbox",
                        "confirmation_frame",
                        "confirmed_frames",
                        "analyzed",
                        "source_image",
                        "overlay_image",
                    ),
                    persons,
                ),
                (
                    "categories_csv",
                    (
                        "session_id",
                        "person_id",
                        "source_frame",
                        "label",
                        "garment",
                        "pixels",
                        "coverage",
                        "present",
                        "color",
                        "mask_path",
                    ),
                    categories,
                ),
                (
                    "aggregates_csv",
                    (
                        "session_id",
                        "kind",
                        "category",
                        "color",
                        "count",
                        "denominator",
                        "ratio",
                        "mean_coverage_present",
                    ),
                    rows,
                ),
            ):
                path = self.root / files[name]
                with path.open("x", encoding="utf-8", newline="") as stream:
                    written.append(path)
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(data)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        return files
