//! Offline paired evaluation. Keep the key and run metadata away from the grader.
//! Only send the JPEG bytes and the fixed prompt to each isolated model session.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    path::Path,
};
use uuid::Uuid;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const DIR: &str = "reports/mscad-ab";
const N: usize = 20;

#[derive(Deserialize)]
struct Object {
    id: String,
    split: String,
    sha256: String,
    width_mm: f64,
    depth_mm: f64,
    height_mm: f64,
}
#[derive(Deserialize)]
struct Key {
    id: String,
    a: String,
    b: String,
}
#[derive(Deserialize)]
struct Run {
    code: String,
    status: String,
    config: Option<String>,
    seconds: Option<f64>,
    calls: Option<u32>,
    repairs: Option<u8>,
    reviews: Option<u8>,
    width: Option<f64>,
    depth: Option<f64>,
    height: Option<f64>,
}
#[derive(Deserialize)]
struct Grade {
    code: String,
    parts: Option<bool>,
    order: Option<bool>,
    invented: Option<bool>,
}
fn read<T: serde::de::DeserializeOwned>(path: &str) -> Result<Vec<T>> {
    Ok(csv::Reader::from_path(path)?
        .deserialize()
        .collect::<std::result::Result<_, _>>()?)
}

fn prepare(objects: &[Object]) -> Result<()> {
    fs::create_dir_all("reports")?;
    fs::create_dir(DIR)?; // Never replace prior grades or generate a second key.
    let mut keys = csv::Writer::from_path(format!("{DIR}/key.csv"))?;
    keys.write_record(["id", "a", "b"])?;
    let mut codes = BTreeSet::new();
    for obj in objects {
        let a = Uuid::new_v4().to_string();
        let b = Uuid::new_v4().to_string();
        keys.serialize((&obj.id, &a, &b))?;
        codes.extend([a, b]);
    }
    keys.flush()?;
    let mut runs =
        String::from("code,status,config,seconds,calls,repairs,reviews,width,depth,height\n");
    let mut grades = String::from("code,parts,order,invented\n");
    for code in codes {
        runs.push_str(&format!("{code},not_run,,,,,,,,\n"));
        grades.push_str(&format!("{code},,,\n"));
    }
    fs::write(format!("{DIR}/runs.csv"), runs)?;
    fs::write(format!("{DIR}/grades.csv"), grades)?;
    Ok(())
}

#[derive(Default)]
struct Counts {
    pass: usize,
    failed: usize,
    missing: usize,
    order: usize,
    invented: usize,
    calls: u64,
    seconds: f64,
}

fn score(obj: &Object, r: &Run, g: &Grade, t: &mut Counts) -> Result<(Option<bool>, String)> {
    if r.status == "not_run" {
        return Ok((None, "not_run".into()));
    }
    let seconds = r
        .seconds
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or("invalid seconds")?;
    let calls = r.calls.ok_or("missing calls")?;
    let repairs = r
        .repairs
        .filter(|n| *n <= 1)
        .ok_or("invalid repair count")?;
    let reviews = r
        .reviews
        .filter(|n| *n <= 1)
        .ok_or("invalid review count")?;
    t.calls += u64::from(calls);
    t.seconds += seconds;
    let stats = format!("{seconds:.1}s · {calls} MCP · {repairs}/{reviews}");
    if r.status == "build_error" {
        t.failed += 1;
        return Ok((Some(false), format!("Lỗi dựng · {stats}")));
    }
    if r.status != "built" {
        return Err("expected not_run, build_error or built".into());
    }
    let [Some(w), Some(d), Some(h)] = [r.width, r.depth, r.height] else {
        return Err("missing CAD dimensions".into());
    };
    if ![w, d, h].iter().all(|x| x.is_finite() && *x > 0.) {
        return Err("invalid CAD dimensions".into());
    }
    let (Some(parts), Some(order), Some(invented)) = (g.parts, g.order, g.invented) else {
        return Ok((None, "Chờ chấm".into()));
    };
    t.missing += usize::from(!parts);
    t.order += usize::from(!order);
    t.invented += usize::from(invented);
    let ok = parts && order;
    t.pass += usize::from(ok);
    let dw = (w / h * obj.height_mm / obj.width_mm - 1.) * 100.;
    let dd = (d / h * obj.height_mm / obj.depth_mm - 1.) * 100.;
    let verdict = if ok { "Đạt" } else { "Chưa đạt" };
    Ok((
        Some(ok),
        format!("{verdict} · {dw:+.1}% / {dd:+.1}% · {stats}"),
    ))
}

fn decision(pairs: usize, a: &Counts, b: &Counts) -> &'static str {
    if pairs != N {
        "Chưa đủ dữ liệu"
    } else if b.pass >= a.pass + 3 && b.failed <= a.failed {
        "Đạt ngưỡng thử nghiệm"
    } else {
        "Chưa đạt ngưỡng thử nghiệm"
    }
}

fn main() -> Result<()> {
    let objects: Vec<_> = read::<Object>("eval/manifest.csv")?
        .into_iter()
        .filter(|o| o.split == "test")
        .collect();
    if objects.len() != N || objects.iter().map(|o| &o.id).collect::<BTreeSet<_>>().len() != N {
        return Err("expected 20 distinct test objects".into());
    }
    for o in &objects {
        let bytes = fs::read(format!("eval/images/{}.jpg", o.id))?;
        if !format!("{:x}", Sha256::digest(bytes)).eq_ignore_ascii_case(&o.sha256) {
            return Err(format!("image changed: {}", o.id).into());
        }
    }
    if !Path::new(DIR).exists() {
        prepare(&objects)?
    }
    let keys = read::<Key>(&format!("{DIR}/key.csv"))?;
    let runs = read::<Run>(&format!("{DIR}/runs.csv"))?;
    let grades = read::<Grade>(&format!("{DIR}/grades.csv"))?;
    if (keys.len(), runs.len(), grades.len()) != (N, 2 * N, 2 * N) {
        return Err("incorrect number of records".into());
    }
    let mut runs: BTreeMap<_, _> = runs.into_iter().map(|r| (r.code.clone(), r)).collect();
    let mut grades: BTreeMap<_, _> = grades.into_iter().map(|g| (g.code.clone(), g)).collect();
    let mut output = String::from(
        "# Đối chứng MSCAD trên 20 ảnh giữ lại\n\nMỗi ô ghi kết quả, sai lệch tương đối W/H và D/H, thời gian, số lần gọi MCP và số lượt sửa / xem lại. Ô not_run chưa được đo.\n\n| Vật thể | A | B |\n|---|---|---|\n",
    );
    let (mut a, mut b) = (Counts::default(), Counts::default());
    let (mut pairs, mut better, mut worse) = (0, 0, 0);
    let mut config = None;
    for obj in objects {
        let key = keys
            .iter()
            .find(|k| k.id == obj.id)
            .ok_or("missing object")?;
        let mut get = |code: &str, counts: &mut Counts| -> Result<_> {
            let r = runs.remove(code).ok_or("missing or duplicate run")?;
            let g = grades.remove(code).ok_or("missing or duplicate grade")?;
            if r.status != "not_run" {
                let fingerprint = r
                    .config
                    .as_ref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("missing shared configuration fingerprint")?;
                if config.get_or_insert_with(|| fingerprint.clone()) != fingerprint {
                    return Err("different run settings".into());
                }
                if code == key.a && r.calls != Some(0) {
                    return Err("SpaceSift call in baseline".into());
                }
            }
            score(&obj, &r, &g, counts)
        };
        let (x, ax) = get(&key.a, &mut a)?;
        let (y, by) = get(&key.b, &mut b)?;
        if let (Some(x), Some(y)) = (x, y) {
            pairs += 1;
            better += usize::from(y && !x);
            worse += usize::from(x && !y);
        }
        output.push_str(&format!("| {} | {} | {} |\n", obj.id, ax, by));
    }
    output.push_str(&format!(
        "\n**{}** · {pairs}/{N} cặp đủ kết quả.\n",
        decision(pairs, &a, &b)
    ));
    if pairs == N {
        output.push_str(&format!("\nTốt lên {better}, xấu đi {worse}.\n"));
        for (name, c) in [("A", a), ("B", b)] {
            output.push_str(&format!("\n- {name} đạt {}/20, lỗi dựng {}, thiếu phần {}, sai thứ tự {}, bịa phần khuất {}, {} lần gọi MCP, {:.1} giây.\n",c.pass,c.failed,c.missing,c.order,c.invented,c.calls,c.seconds));
        }
    }
    fs::write(format!("{DIR}/results.md"), output)?;
    println!("20 verified images, {pairs} scored pairs");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gate_requires_all_pairs_three_extra_successes_and_no_extra_build_failures() {
        let a = Counts {
            pass: 11,
            failed: 1,
            ..Counts::default()
        };
        let mut b = Counts {
            pass: 14,
            failed: 1,
            ..Counts::default()
        };
        assert_eq!(decision(19, &a, &b), "Chưa đủ dữ liệu");
        assert_eq!(decision(20, &a, &b), "Đạt ngưỡng thử nghiệm");
        b.failed = 2;
        assert_eq!(decision(20, &a, &b), "Chưa đạt ngưỡng thử nghiệm");
        b.failed = 0;
        b.pass = 13;
        assert_eq!(decision(20, &a, &b), "Chưa đạt ngưỡng thử nghiệm");
    }
}
