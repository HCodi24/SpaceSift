use crate::regions::DepthMap;
use image::{Rgb, RgbImage};
use serde_json::{Value, json};

#[derive(Default, Clone, Copy)]
struct Cell {
    rgb: [u64; 3],
    near: f64,
    edges: u64,
    count: u64,
}

// Sample in oriented source coordinates. Never infer depth from color contrast.
pub fn extract(rgb: &RgbImage, depth: Option<&DepthMap>, preview: bool) -> (Value, Option<RgbImage>) {
    let (w,h) = rgb.dimensions();
    let depth = depth.filter(|d| (d.width,d.height)==(w,h) && d.values.len()==w as usize*h as usize);
    let scale = w.max(h).max(768);
    let (sw,sh) = ((w*768/scale).max(1),(h*768/scale).max(1));
    let mut cells = [Cell::default();100];
    let mut out = preview.then(|| RgbImage::new(sw,sh));
    for j in 0..sh {
        for i in 0..sw {
            let (x,y) = ((2*i+1)*w/(2*sw),(2*j+1)*h/(2*sh));
            let p = rgb.get_pixel(x,y).0;
            let right = rgb.get_pixel((x+(w/sw).max(1)).min(w-1),y);
            let down = rgb.get_pixel(x,(y+(h/sh).max(1)).min(h-1));
            let mut contrast = 0;
            let cell = &mut cells[((j*10/sh)*10+i*10/sw) as usize];
            for k in 0..3 {
                cell.rgb[k] += p[k] as u64;
                contrast = contrast.max(p[k].abs_diff(right[k])).max(p[k].abs_diff(down[k]));
            }
            let z = depth.map(|d| d.values[(y*w+x) as usize].clamp(0.,1.));
            cell.near += z.unwrap_or_default() as f64;
            cell.edges += u64::from(contrast>=22);
            cell.count += 1;
            if let Some(img) = &mut out {
                // Preserve hue and fine RGB transitions even where the depth map is flat.
                let gain = z.map_or(1., |v| 0.84+0.32*v);
                let edge = (contrast as f32/255.).min(0.7);
                img.put_pixel(i,j,Rgb(p.map(|v| (v as f32*gain*(1.-edge)).round() as u8)));
            }
        }
    }
    let mut colors = Vec::new();
    let mut edges = Vec::new();
    let mut near = Vec::new();
    for row in cells.chunks(10) {
        let (mut color,mut edge,mut distance) = (String::new(),String::new(),String::new());
        for c in row {
            if c.count==0 {
                color.push_str("---");
                edge.push('-');
                distance.push('-');
                continue;
            }
            for v in c.rgb {
                color.push(char::from_digit(((v/c.count)/16) as u32,16).unwrap());
            }
            edge.push(char::from_digit(((c.edges*30+c.count-1)/c.count).min(9) as u32,10).unwrap());
            distance.push(char::from_digit((c.near*9./c.count as f64).round() as u32,10).unwrap());
        }
        colors.push(color);
        edges.push(edge);
        near.push(distance);
    }
    (json!({"rgb":colors,"edges":edges,"near":depth.map(|_|near)}),out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chromatic_edge_survives_flat_depth() {
        let img=RgbImage::from_fn(100,100,|x,_| if x<50 {Rgb([255,0,0])} else {Rgb([0,76,0])});
        let d=DepthMap{width:100,height:100,values:vec![0.5;10000]};
        let (v,pic)=extract(&img,Some(&d),true);
        assert_eq!(v["edges"][0],"0000300000");
        assert_eq!(v["near"][0],"5555555555");
        assert!(v["rgb"][0].as_str().unwrap().starts_with("f00"));
        assert_eq!(pic.unwrap().dimensions(),(100,100));
        let (flat,pic)=extract(&img,None,false);
        assert!(flat["near"].is_null() && pic.is_none());
        assert_eq!(v["edges"],flat["edges"]);
    }
}
