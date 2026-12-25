import type { ResearchGroup } from "@/lib/contracts";

export default function GroupSwitch({
  groups,
  value,
  onChange,
}: {
  groups: ResearchGroup[];
  value: string;
  onChange: (id: string) => void;
}) {
  return (
    <div className="group-switch" role="group" aria-label="Nhóm thí nghiệm">
      {groups.map((g) => (
        <button
          key={g.id}
          type="button"
          aria-pressed={g.id === value}
          onClick={() => onChange(g.id)}
        >
          <strong>{g.title.split(" · ")[0]}</strong>
          <span>{g.models.map((m) => m.id.toUpperCase()).join(", ")}</span>
        </button>
      ))}
    </div>
  );
}
