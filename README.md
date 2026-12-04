# Healthy Plate

เว็บแอปตรวจสัดส่วนอาหารในจาน ถ่ายรูปจากด้านบน ระบบจะแยกพื้นที่เป็นผัก ข้าว-แป้ง และโปรตีน แล้วเทียบกับจานสุขภาพ 2:1:1 ให้คะแนน 0–100 พร้อมคำแนะนำภาษาไทย

โปรเจกต์วิชา CSC447 Image Processing and Computer Vision

![ตัวอย่างผลลัพธ์](docs/figures/examples.jpg)

## วิธีรัน

ต้องมี Python 3.12

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python api/app.py
```

Windows ใช้ `.venv\Scripts\activate` แทนบรรทัดที่สอง

เปิด http://127.0.0.1:5001 แล้วเลือกรูปจาน หรือกดจานตัวอย่าง โมเดลอยู่ใน `models/` แล้ว ไม่ต้องดาวน์โหลดเพิ่ม

## ทำงานอย่างไร

1. **หาจาน** ด้วย YOLOE-26 (สำรองด้วย Canny และ ellipse fitting)
2. **แยกกลุ่มอาหาร** ด้วย YOLO26n-seg ที่เทรนเอง 5 กลุ่ม: ผัก ข้าว-แป้ง โปรตีน ผลไม้ อื่น ๆ
3. **คิดสัดส่วนพื้นที่** ของผัก ข้าว-แป้ง และโปรตีน
4. **ให้คะแนน** `100 × (1 − TVD / 0.75)` โดย TVD คือระยะห่างจากเป้า 50/25/25
5. **แนะนำ** ว่าควรเพิ่มหรือลดอะไร โดยใช้กฎที่เขียนไว้

## ผลลัพธ์

วัดจากสัดส่วนพื้นที่ที่คลาดเฉลี่ย (Ratio MAE) ยิ่งต่ำยิ่งดี

| ชุดทดสอบ | รูป | โมเดลของเรา | แยกด้วยสี (baseline) |
|---|---|---|---|
| FoodSeg103 | 1,267 | **10.7%** | 30.1% |
| จานอาหารไทย | 55 | **12.6%** | 26.6% |
| อาหารไทยจากเว็บ | 74 | **11.8%** | 22.3% |
| อาหารหลายสัญชาติ | 92 | **14.9%** | 26.3% |

รายละเอียด เกณฑ์ที่ผ่านและไม่ผ่าน และข้อจำกัด อยู่ใน [docs/RESULTS.md](docs/RESULTS.md)

## โครงสร้างไฟล์

| โฟลเดอร์ | มีอะไร |
|---|---|
| `src/healthy_plate/` | หาจาน แยกกลุ่มอาหาร คิดคะแนน คำแนะนำ |
| `api/` | Flask API |
| `web/` | หน้าเว็บ |
| `models/` | โมเดลที่แอปใช้ 2 ไฟล์ |
| `scripts/` | เตรียมข้อมูล เทรน วัดผล ทำกราฟ |
| `notebooks/` | notebook สำหรับเทรนบน Google Colab |
| `tests/` | ชุดทดสอบโค้ด รันด้วย `python -m pytest` |

## เทรนซ้ำ

ดาวน์โหลด FoodSeg103 (ประมาณ 1.2 GB) แล้วแปลงเป็น 5 กลุ่ม

```bash
python -c "from huggingface_hub import snapshot_download as s; s('EduardoPacheco/FoodSeg103', repo_type='dataset', local_dir='data/raw/foodseg103', allow_patterns=['data/*.parquet'])"
python scripts/prepare_foodseg103.py
```

จากนั้นเปิด `notebooks/train_on_colab.ipynb` บน Colab (T4 GPU) โมเดลที่แอปใช้เทรนด้วย `notebooks/train_joint_on_colab.ipynb` ซึ่งต้องใช้รูปอาหารไทยและหลายสัญชาติเพิ่ม รูปชุดนี้ไม่ได้อยู่ใน repo เพราะบางส่วนไม่มีสิทธิ์เผยแพร่ จึงเทรนซ้ำให้ได้โมเดลเดียวกันจาก repo นี้อย่างเดียวไม่ได้

## ข้อจำกัด

- อาหารที่ปนกันหรือราดซอสหนา เช่น แกงราดข้าว ยังพลาดได้ง่าย
- พิซซ่า เบอร์เกอร์ และของทอดชุบแป้ง ไม่ให้คะแนน เพราะแยกกลุ่มไม่ได้
- ไม่นับแคลอรี และไม่ใช่คำแนะนำทางการแพทย์

## ที่มา

- [FoodSeg103](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103) (Wu et al., 2021) รูปตัวอย่างในแอปมาจากชุดนี้
- [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 และ YOLOE-26 (AGPL-3.0)
- จานสุขภาพ 2:1:1 กรมอนามัย และ Harvard Healthy Eating Plate

## สัญญาอนุญาต

โค้ดใช้ [AGPL-3.0](LICENSE) ตาม Ultralytics ส่วนรูปตัวอย่างเป็นของ FoodSeg103
