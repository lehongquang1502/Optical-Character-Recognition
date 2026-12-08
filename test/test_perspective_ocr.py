"""Inference-only perspective test for the saved Vietnamese OCR checkpoint."""

import argparse
import json
import math
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "image_test" / "bang-hieu-tap-hoa-1-780x440.jpg"

# Hand-marked coordinates on the bundled 780 x 440 image.
# Point order: top-left, top-right, bottom-right, bottom-left.
SAMPLE_BOARD = [(64, 10), (694, 79), (708, 274), (72, 258)]
SAMPLE_LINES = {
    "store_name": ([(251, 96), (674, 138), (679, 185), (253, 157)], "Bách hóa NGUYÊN NHÃ"),
    "address": ([(220, 220), (468, 233), (469, 258), (221, 249)], "51B Trần Quang Diệu, P13, Quận 3"),
    "phone": ([(486, 231), (603, 237), (604, 261), (487, 256)], "ĐT: 0938.933.154"),
}


def auto_crop_whitespace(pil_img, threshold=200, pad=4):
    """Tự động cắt bỏ vùng lề trắng thừa xung quanh dòng chữ"""
    gray = pil_img.convert('L')

    img_np = np.array(gray)
    # Nếu nền sáng (trung bình > 127), đảo ngược để tìm vùng chữ đen
    if np.mean(img_np) > 127:
        mask = img_np < threshold
    else:
        mask = img_np > (255 - threshold)

    coords = np.argwhere(mask)
    if coords.size == 0:
        return pil_img

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    # Chừa lại một viền nhỏ (pad=4 pixel) để không cắt lẹm vào dấu tiếng Việt
    h, w = img_np.shape
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(h, y1 + pad)
    x1 = min(w, x1 + pad)

    return pil_img.crop((x0, y0, x1, y1))

def preprocess_auto_invert(image):
    """
    Chuyển ảnh sang grayscale và tự động đảo màu nếu nền tối, chữ sáng.
    """
    gray = image.convert('L')  # chuyển grayscale
    mean_brightness = np.array(gray).mean()

    # Nếu ảnh quá tối → khả năng nền tối, chữ sáng → đảo màu
    if mean_brightness < 127:
        gray = ImageOps.invert(gray)

    return gray

def resize_with_padding(image, target_size=(32, 256), pad_color=255):
    """
    Resize ảnh chuẩn cho Single-line OCR:
    - Cố định chiều cao theo target_h, giữ nguyên tỷ lệ ngang-dọc.
    - LUÔN CĂN TRÁI (paste_x = 0) để đồng bộ Positional Encoding.
    - Padding phần dư sang bên phải.
    """
    target_h, target_w = target_size
    original_w, original_h = image.size

    # 1. Luôn scale dựa trên chiều cao để chiều cao chữ luôn đạt target_h (ví dụ 32px)
    scale = target_h / float(original_h)
    new_h = target_h
    new_w = int(round(original_w * scale))

    # Nếu chiều rộng sau khi scale vượt quá target_w của khung,
    # ta buộc phải scale theo chiều rộng để không bị cắt cụt chữ
    if new_w > target_w:
        scale = target_w / float(original_w)
        new_w = target_w
        new_h = max(1, int(round(original_h * scale)))

    # Resize ảnh với bộ lọc LANCZOS để giữ nét chữ sắc nét nhất
    resized_image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 2. Tạo ảnh nền (mặc định màu trắng `255` cho ảnh văn bản thông thường)
    mode = image.mode
    if mode == 'L':
        fill = pad_color
    else:
        fill = (pad_color, pad_color, pad_color)

    new_image = Image.new(mode, (target_w, target_h), fill)

    # 3. CĂN TRÁI TUYỆT ĐỐI (paste_x = 0) giúp chữ đầu luôn ở vị trí pe[0]
    paste_x = 0
    # Căn giữa theo chiều dọc nếu new_h nhỏ hơn target_h một chút (rất hiếm khi xảy ra)
    paste_y = (target_h - new_h) // 2

    new_image.paste(resized_image, (paste_x, paste_y))

    return new_image


# Tạo từ điển ký tự
def build_vocab():
    """Tạo bộ từ điển chuyển đổi ký tự <-> index với chuẩn hóa NFC"""
    vocab = {}
    special_tokens = ['<pad>', '<sos>', '<eos>', '<unk>']
    for i, token in enumerate(special_tokens):
        vocab[token] = i

    # Bảng ký tự tiếng Việt đầy đủ hoa/thường, số và ký tự đặc biệt
    chars = r'''aáàạảãăắằặẳẵâấầậẩẫbcdđeéèẹẻẽêếềệểễfghiíìịỉĩjklmnoóòọỏõôốồộổỗơớờợởỡpqrstuúùụủũưứừựửữvwxyýỳỵỷỹzAÁÀẠẢÃĂẮẰẶẲẴÂẤẦẬẨẪBCDĐEÉÈẸẺẼÊẾỀỆỂỄFGHIÍÌỊỈĨJKLMNOÓÒỌỎÕÔỐỒỘỔỖƠỚỜỢỞỠPQRSTUÚÙỤỦŨƯỨỪỰỬỮVWXYÝỲỴỶỸZ0123456789!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ '''
    chars = unicodedata.normalize('NFC', chars)
    for char in chars:
        if char not in vocab:
            vocab[char] = len(vocab)

    return vocab


def indices_to_text(indices, vocab_inv, vocab):
    """Chuyển đổi chuỗi indices thành văn bản"""
    text = []
    eos_idx = vocab['<eos>']
    pad_idx = vocab['<pad>']
    sos_idx = vocab['<sos>']

    if isinstance(indices, torch.Tensor):
        indices = indices.tolist()

    for idx in indices:
        if idx == eos_idx:
            break
        elif idx in [pad_idx, sos_idx]:
            continue
        else:
            text.append(vocab_inv.get(idx, '?'))
    return ''.join(text)


class CNN_Backbone(nn.Module):
    def __init__(self, d_model):
        super(CNN_Backbone, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Pool 1 & 2: Giảm cả H và W đi 2 lần (Tổng cộng chia 4 theo chiều rộng)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Pool 3: Chỉ giảm chiều cao (H), GIỮ NGUYÊN chiều rộng (W) để không bị dính chữ
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))

        self.conv4 = nn.Conv2d(256, d_model, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(d_model)

        # Gộp chiều cao (H) về đúng bằng 1 bất kể kích thước ảnh đầu vào
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        x = self.relu(self.bn4(self.conv4(x)))

        # Đưa chiều cao H về 1 -> Kích thước: (Batch, d_model, 1, W_feat)
        x = self.adaptive_pool(x)
        x = self.dropout(x)

        # Bỏ chiều H=1 và đảo chiều thành (Batch, W_feat, d_model)
        features = x.squeeze(2).permute(0, 2, 1)
        return features


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Shape chuẩn cho batch_first=True: (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x có shape: (Batch_size, Seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class OCRTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_decoder_layers,
                 dim_feedforward, dropout, max_seq_length, sos_idx, eos_idx):
        super(OCRTransformer, self).__init__()
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx

        self.backbone = CNN_Backbone(d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=1000, dropout=dropout)
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=num_decoder_layers
        )
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def create_memory_mask(self, src, memory_len):
        """
        Tạo memory_key_padding_mask từ ảnh gốc `src` (B, C, H, W):
        - Tìm cột cuối cùng có chứa nét chữ trên ảnh gốc.
        - Chỉ mask phần Padding nằm BÊN PHẢI nét chữ cuối cùng (bảo toàn khoảng trắng giữa các từ).
        - Quy đổi sang độ dài `memory_len` tương ứng sau khi qua CNN.
        """
        _, _, _, W = src.size()
        device = src.device

        # 1. Tìm các cột trên ảnh gốc có chứa nét chữ (độ lệch chuẩn theo chiều dọc H > 1e-4)
        col_std = src.mean(dim=1).std(dim=1)  # Shape: (Batch, W)
        has_text = (col_std > 1e-4)           # True ở cột có nét chữ, False ở cột màu nền đồng nhất

        # 2. Tìm chỉ số cột cuối cùng có chữ cho từng ảnh trong Batch
        col_indices = torch.arange(W, device=device).unsqueeze(0)  # (1, W)
        last_text_col = torch.where(has_text, col_indices, torch.tensor(-1, device=device)).max(dim=1)[0]

        # Độ rộng hợp lệ tính bằng pixel trên ảnh gốc (tối thiểu là 1 để tránh lỗi NaN)
        valid_widths = (last_text_col + 1).clamp(min=1)  # Shape: (Batch,)

        # 3. Quy đổi sang độ dài trên `memory` sau khi bị CNN nén (W / memory_len = 4)
        downsample_ratio = W / float(memory_len)
        # Làm tròn lên và cộng 1 cột đệm an toàn để không cắt lẹm Receptive Field của chữ cuối
        valid_memory_lens = torch.ceil(valid_widths.float() / downsample_ratio).long() + 1
        valid_memory_lens = valid_memory_lens.clamp(max=memory_len)  # Shape: (Batch,)

        # 4. Tạo mask kiểu bool (True tại các vị trí padding bên phải cần che đi)
        mem_indices = torch.arange(memory_len, device=device).unsqueeze(0)  # (1, memory_len)
        memory_padding_mask = mem_indices >= valid_memory_lens.unsqueeze(1) # (Batch, memory_len)

        return memory_padding_mask

    def create_mask(self, tgt):
        tgt_seq_len = tgt.size(1)
        tgt_mask = torch.triu(
            torch.ones((tgt_seq_len, tgt_seq_len), device=tgt.device, dtype=torch.bool),
            diagonal=1
        )
        tgt_padding_mask = (tgt == 0)
        return tgt_mask, tgt_padding_mask

    def forward(self, src, tgt=None):
        memory = self.backbone(src)
        memory = self.pos_encoder(memory)
        memory_key_padding_mask = self.create_memory_mask(src, memory.size(1))

        if tgt is not None:
            tgt_embeddings = self.token_embedding(tgt) * math.sqrt(self.d_model)
            tgt_embeddings = self.pos_encoder(tgt_embeddings)
            tgt_mask, tgt_padding_mask = self.create_mask(tgt)

            output = self.decoder(
                tgt=tgt_embeddings,
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )
            return self.output_layer(output)
        else:
            return self.greedy_decode(memory, memory_key_padding_mask, max_len=self.max_seq_length)

    def greedy_decode(self, memory, memory_key_padding_mask=None, max_len=50):
        device = memory.device
        batch_size = memory.size(0)
        ys = torch.full((batch_size, 1), self.sos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tgt_emb = self.token_embedding(ys) * math.sqrt(self.d_model)
            tgt_emb = self.pos_encoder(tgt_emb)
            tgt_mask, tgt_padding_mask = self.create_mask(ys)

            out = self.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )
            prob = self.output_layer(out[:, -1, :])
            next_word = prob.argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_word], dim=1)

            finished |= (next_word.squeeze(1) == self.eos_idx)
            if finished.all():
                break

        return ys


def warp_quad(image, points):
    quad = np.asarray(points, dtype=np.float32)
    top_left, top_right, bottom_right, bottom_left = quad
    width = round(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = round(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))
    if min(width, height) < 2 or not cv2.isContourConvex(quad):
        raise ValueError("Expected a convex quadrilateral in clockwise corner order.")
    target = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    matrix = cv2.getPerspectiveTransform(quad, target)
    return cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE), matrix


def crop_bounds(image, points):
    height, width = image.shape[:2]
    points = np.asarray(points)
    x0, y0 = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1, (width, height))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Crop is empty or outside the image.")
    return image[y0:y1, x0:x1]


def model_input(crop):
    image = Image.fromarray(crop)
    image = resize_with_padding(preprocess_auto_invert(auto_crop_whitespace(image)))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy((pixels - 0.5) / 0.5).unsqueeze(0)
    return image, tensor


def load_model(checkpoint, vocab, device):
    model = OCRTransformer(
        vocab_size=len(vocab), d_model=384, nhead=8, num_decoder_layers=3,
        dim_feedforward=1024, dropout=0.3, max_seq_length=100,
        sos_idx=vocab["<sos>"], eos_idx=vocab["<eos>"],
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def read_crops(model, vocab, crops, output_dir, device):
    if not crops:
        return {}
    inputs = []
    for name, crop in crops.items():
        prepared, tensor = model_input(crop)
        Image.fromarray(crop).save(output_dir / f"{name}_crop.png")
        prepared.save(output_dir / f"{name}_input.png")
        inputs.append(tensor)
    sequences = model(torch.stack(inputs).to(device)).cpu()
    inverse = {index: token for token, index in vocab.items()}
    return {name: indices_to_text(seq, inverse, vocab) for name, seq in zip(crops, sequences)}


def character_error_rate(reference, prediction):
    reference = unicodedata.normalize("NFC", reference)
    prediction = unicodedata.normalize("NFC", prediction)
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(prediction, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1] / len(reference)


def detect_crops(reader, image, name, output_dir):
    horizontal, free = reader.detect(
        image, canvas_size=1400, mag_ratio=1.4,
        text_threshold=0.6, link_threshold=0.3, low_text=0.3,
        width_ths=0.5, ycenter_ths=0.5,
    )
    annotated = image.copy()
    regions = []
    for left, right, top, bottom in horizontal[0]:
        regions.append(("horizontal", [(left, top), (right, top), (right, bottom), (left, bottom)]))
    regions.extend(("free", quad) for quad in free[0])
    crops, boxes = {}, {}
    for index, (kind, quad) in enumerate(regions, 1):
        try:
            crop = warp_quad(image, quad)[0] if kind == "free" else crop_bounds(image, quad)
        except ValueError:
            continue
        crop_name = f"craft_{name}_{index:02d}_{kind}"
        crops[crop_name] = crop
        polygon = np.asarray(quad, dtype=np.int32)
        boxes[crop_name] = polygon.tolist()
        cv2.polylines(annotated, [polygon], True, (255, 0, 0), 2)
        cv2.putText(annotated, str(index), tuple(polygon[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    Image.fromarray(annotated).save(output_dir / f"craft_{name}.png")
    return crops, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "best_ocr_model.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "test" / "results")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or a specific CUDA device")
    parser.add_argument("--craft", action="store_true", help="Also run CRAFT on both images. First run may download weights.")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    vocab = build_vocab()
    model = load_model(args.checkpoint, vocab, device)
    with Image.open(SAMPLE_IMAGE) as source:
        image = np.array(source.convert("RGB"))
    if image.shape[:2] != (440, 780):
        raise ValueError("The hand-marked coordinates require the bundled 780 x 440 sample.")
    straight, matrix = warp_quad(image, SAMPLE_BOARD)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(straight).save(args.output_dir / "board_rectified.png")

    crops = {}
    for name, (points, _) in SAMPLE_LINES.items():
        straight_points = cv2.perspectiveTransform(np.float32([points]), matrix)[0]
        crops[f"{name}_original"] = crop_bounds(image, points)
        crops[f"{name}_rectified"] = crop_bounds(straight, straight_points)
    predictions = read_crops(model, vocab, crops, args.output_dir, device)

    report = {"checkpoint": str(args.checkpoint), "device": str(device), "lines": {}}
    for name, (_, expected) in SAMPLE_LINES.items():
        line = {"expected": expected}
        for variant in ("original", "rectified"):
            prediction = predictions[f"{name}_{variant}"]
            line[variant] = {"text": prediction, "cer": character_error_rate(expected, prediction)}
        report["lines"][name] = line

    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, line in report["lines"].items():
        print(f"\n{name}\n  expected   {line['expected']}")
        for variant in ("original", "rectified"):
            result = line[variant]
            print(f"  {variant:10} {result['text']!r} (CER {result['cer']:.1%})")
    print(f"\nReport: {report_path}")

    if args.craft:
        try:
            import easyocr
        except ImportError as error:
            raise SystemExit("Install easyocr to use --craft.") from error
        reader = easyocr.Reader(["vi", "en"], gpu=args.device if device.type == "cuda" else False, recognizer=False)
        report["craft"] = {}
        # Use the same board area for the detector comparison.
        board_original = crop_bounds(image, SAMPLE_BOARD)
        for name, board in (("original", board_original), ("rectified", straight)):
            found, boxes = detect_crops(reader, board, name, args.output_dir)
            texts = read_crops(model, vocab, found, args.output_dir, device)
            report["craft"][name] = {
                key: {"box": boxes[key], "text": text} for key, text in texts.items()
            }
            print(f"CRAFT {name}: {len(texts)} regions")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
