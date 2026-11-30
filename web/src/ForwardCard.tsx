import { useEffect, useState } from "react";
import { api, type ForwardReport, type ForwardStatus } from "./api";
import { day, num, pct } from "./format";
import { Term } from "./help";
import { Card, Note, TableWrap, V } from "./ui";

const TONE: Record<ForwardStatus, string> = { collecting: "", continue: "", adopt: "pos", reject: "neg" };

/** The forward test (forward.py): decisions frozen the day they were made, scored on the weeks after; ROADMAP.md. */
export function ForwardCard() {
  const [r, setR] = useState<ForwardReport | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { api.forward().then(setR).catch((e) => setError((e as Error).message)); }, []);
  if (error) return <Card title="Проверка вперёд"><Note kind="warn">Не посчиталось: {error}</Note></Card>;
  if (!r) return null;
  return (
    <Card title="Проверка вперёд" sub={<>Решения записаны в день, когда приняты, и считаются только на неделях после: <Term k="forward_test">подогнать их под историю нельзя</Term>. Правила вывода заданы заранее (ROADMAP.md). Журнал ведёт план на сервере; сюда он приходит командой <code>scripts/vps/pull.sh</code>.</>}>
      <p className="period">
        {r.started ? <>Журнал с {day(r.started)}, записей {r.entries}, последнее решение {r.last_formed ? day(r.last_formed) : "—"}, недели до {day(r.panel_to)}</> : "Журнал пуст"}
      </p>
      {r.notes.length > 0 && <Note><ul>{r.notes.map((n) => <li key={n}>{n}</li>)}</ul></Note>}
      <TableWrap label="Гипотезы">
        <table className="compact">
          <thead><tr><th>Гипотеза</th><th className="r">Месяцев</th><th className="r">База</th><th className="r">Кандидат</th>
            <th className="r">Разница в месяц</th><th className="r">t</th><th>Вывод</th></tr></thead>
          <tbody>
            {r.hypotheses.map((h) => (
              <tr key={h.key}>
                <td>{h.title}<br /><small className="muted">{h.base_title} → {h.candidate_title}; переход при t ≥ {num(h.adopt_t, 1)} не раньше {h.min_months} мес., отказ после {h.max_months}</small></td>
                <td className="r">{h.months}</td>
                <td className="r">{h.base_return === null ? "—" : pct(h.base_return, 1, true)}</td>
                <td className="r">{h.candidate_return === null ? "—" : pct(h.candidate_return, 1, true)}</td>
                <td className="r"><V x={h.diff_month} f={(v) => (v === null || v === undefined ? "—" : pct(v, 2, true))} /></td>
                <td className="r">{h.t === null ? "—" : num(h.t, 1)}</td>
                <td><span className={TONE[h.status]}>{h.text}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <TableWrap label="Варианты">
        <table className="compact">
          <thead><tr><th>Вариант</th><th className="r">Решений</th><th className="r">Недель</th><th className="r">С</th><th className="r">Доходность</th></tr></thead>
          <tbody>
            {r.variants.map((v) => (
              <tr key={v.key}>
                <td>{v.title}</td>
                <td className="r">{v.entries}</td>
                <td className="r">{v.weeks}</td>
                <td className="r">{v.from ? day(v.from) : "—"}</td>
                <td className="r">{v.return === null ? "—" : <V x={v.return} f={(x) => pct(x, 1, true)} />}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      {r.revisions.length > 0 && (
        <Note kind="warn">
          <p><b>Решения, которые сегодня считаются иначе</b> — пересмотр данных или заглядывание вперёд в расчёте:</p>
          <ul>{r.revisions.map((x) => <li key={x.variant + x.formed}>{x.variant}, {day(x.formed)}: +{x.added.join(", ")} −{x.removed.join(", ")}</li>)}</ul>
        </Note>
      )}
    </Card>
  );
}
