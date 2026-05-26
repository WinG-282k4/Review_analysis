import os
import json
import pandas as pd
from io import BytesIO
from django.shortcuts import render, redirect, get_object_or_404
from django.http import HttpResponse, JsonResponse
from django.contrib import messages
from django.conf import settings

from .models import AnalysisResult
from .ai_service import predict_labels

# Label mapping
LABEL_MAP = {
    2:  'Tích cực',
    1:  'Trung bình',
    0:  'Tiêu cực',
    -1: 'Không đề cập',
}

LABEL_COLOR = {
    2:  'positive',
    1:  'neutral',
    0:  'negative',
    -1: 'na',
}


def index(request):
    """Trang chủ - form upload file"""
    recent = AnalysisResult.objects.all()[:5]
    return render(request, 'analyzer/index.html', {'recent': recent})


def upload_file(request):
    """Xử lý upload và phân tích file"""
    if request.method != 'POST':
        return redirect('index')

    uploaded_file = request.FILES.get('file')
    if not uploaded_file:
        messages.error(request, 'Vui lòng chọn file CSV hoặc Excel!')
        return redirect('index')

    filename = uploaded_file.name
    ext = os.path.splitext(filename)[1].lower()

    # Đọc file
    try:
        if ext == '.csv':
            df = pd.read_csv(uploaded_file, encoding='utf-8')
        elif ext in ['.xlsx', '.xls']:
            df = pd.read_excel(uploaded_file)
        else:
            messages.error(request, 'Chỉ hỗ trợ file .csv, .xlsx, .xls!')
            return redirect('index')
    except Exception as e:
        messages.error(request, f'Lỗi đọc file: {str(e)}')
        return redirect('index')

    # Kiểm tra cột 'content'
    if 'content' not in df.columns:
        messages.error(request, "File phải có cột 'content' chứa nội dung đánh giá!")
        return redirect('index')

    # Gán nhãn bằng AI
    try:
        results = []
        for text in df['content'].fillna(''):
            labels = predict_labels(str(text))
            results.append(labels)

        labels_df = pd.DataFrame(results)
        df['quality'] = labels_df['quality'].values
        df['package'] = labels_df['package'].values
        df['shipping'] = labels_df['shipping'].values

    except Exception as e:
        messages.error(request, f'Lỗi khi phân tích: {str(e)}')
        return redirect('index')

    # Thống kê
    def compute_stats(series):
        counts = {
            'positive': int((series == 2).sum()),
            'neutral':  int((series == 1).sum()),
            'negative': int((series == 0).sum()),
            'na':       int((series == -1).sum()),
        }
        total = len(series)
        pcts = {k: round(v / total * 100, 1) if total > 0 else 0 for k, v in counts.items()}
        return {'counts': counts, 'percentages': pcts, 'total': total}

    quality_stats  = compute_stats(df['quality'])
    package_stats  = compute_stats(df['package'])
    shipping_stats = compute_stats(df['shipping'])

    # Lưu file kết quả
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    base_name = os.path.splitext(filename)[0]
    result_filename = f"{base_name}_labeled.csv"
    result_path = os.path.join(settings.MEDIA_ROOT, result_filename)
    df.to_csv(result_path, index=False, encoding='utf-8-sig')

    # Lưu vào DB
    result = AnalysisResult.objects.create(
        original_filename=filename,
        total_reviews=len(df),
        result_file=result_filename,
        quality_stats=json.dumps(quality_stats),
        package_stats=json.dumps(package_stats),
        shipping_stats=json.dumps(shipping_stats),
    )

    messages.success(request, f'Phân tích thành công {len(df)} đánh giá!')
    return redirect('dashboard', result_id=result.id)


def analyze_text(request):
    """Phân tích một đánh giá đơn lẻ từ chatbox (AJAX - POST)"""
    if request.method != 'POST':
        return JsonResponse({'error': 'Method not allowed'}, status=405)

    try:
        body = json.loads(request.body)
        text = body.get('text', '').strip()
    except json.JSONDecodeError:
        text = request.POST.get('text', '').strip()

    if not text:
        return JsonResponse({'error': 'Vui lòng nhập nội dung đánh giá!'}, status=400)

    try:
        labels = predict_labels(text)
        result = {
            'quality':  {'value': labels['quality'],  'label': LABEL_MAP.get(labels['quality'],  '?'), 'color': LABEL_COLOR.get(labels['quality'],  'na')},
            'package':  {'value': labels['package'],  'label': LABEL_MAP.get(labels['package'],  '?'), 'color': LABEL_COLOR.get(labels['package'],  'na')},
            'shipping': {'value': labels['shipping'], 'label': LABEL_MAP.get(labels['shipping'], '?'), 'color': LABEL_COLOR.get(labels['shipping'], 'na')},
        }
        return JsonResponse({'success': True, 'result': result, 'text': text})
    except Exception as e:
        return JsonResponse({'error': f'Lỗi phân tích: {str(e)}'}, status=500)


def dashboard(request, result_id):
    """Trang dashboard thống kê"""
    result = get_object_or_404(AnalysisResult, id=result_id)

    quality_stats  = result.get_quality_stats()
    package_stats  = result.get_package_stats()
    shipping_stats = result.get_shipping_stats()

    # Đọc preview dữ liệu
    preview_rows = []
    result_path = os.path.join(settings.MEDIA_ROOT, result.result_file)
    if os.path.exists(result_path):
        df = pd.read_csv(result_path, encoding='utf-8-sig')
        for _, row in df.head(20).iterrows():
            preview_rows.append({
                'content':  str(row.get('content', ''))[:200],
                'quality':  LABEL_MAP.get(int(row.get('quality', -1)), '?'),
                'package':  LABEL_MAP.get(int(row.get('package', -1)), '?'),
                'shipping': LABEL_MAP.get(int(row.get('shipping', -1)), '?'),
                'quality_color':  LABEL_COLOR.get(int(row.get('quality', -1)), 'na'),
                'package_color':  LABEL_COLOR.get(int(row.get('package', -1)), 'na'),
                'shipping_color': LABEL_COLOR.get(int(row.get('shipping', -1)), 'na'),
            })

    context = {
        'result': result,
        'quality_stats':  quality_stats,
        'package_stats':  package_stats,
        'shipping_stats': shipping_stats,
        'preview_rows':   preview_rows,
        'quality_json':   json.dumps([
            quality_stats['counts']['positive'],
            quality_stats['counts']['neutral'],
            quality_stats['counts']['negative'],
            quality_stats['counts']['na'],
        ]),
        'package_json': json.dumps([
            package_stats['counts']['positive'],
            package_stats['counts']['neutral'],
            package_stats['counts']['negative'],
            package_stats['counts']['na'],
        ]),
        'shipping_json': json.dumps([
            shipping_stats['counts']['positive'],
            shipping_stats['counts']['neutral'],
            shipping_stats['counts']['negative'],
            shipping_stats['counts']['na'],
        ]),
    }
    return render(request, 'analyzer/dashboard.html', context)


def download_result(request, result_id):
    """Tải file kết quả đã gán nhãn"""
    result = get_object_or_404(AnalysisResult, id=result_id)
    result_path = os.path.join(settings.MEDIA_ROOT, result.result_file)

    if not os.path.exists(result_path):
        messages.error(request, 'File không tồn tại!')
        return redirect('dashboard', result_id=result_id)

    with open(result_path, 'rb') as f:
        content = f.read()

    response = HttpResponse(content, content_type='text/csv; charset=utf-8-sig')
    response['Content-Disposition'] = f'attachment; filename="{result.result_file}"'
    return response


def history(request):
    """Lịch sử phân tích"""
    results = AnalysisResult.objects.all()
    return render(request, 'analyzer/history.html', {'results': results})


def delete_result(request, result_id):
    """Xóa kết quả phân tích"""
    result = get_object_or_404(AnalysisResult, id=result_id)
    result_path = os.path.join(settings.MEDIA_ROOT, result.result_file)
    if os.path.exists(result_path):
        os.remove(result_path)
    result.delete()
    messages.success(request, 'Đã xóa kết quả phân tích!')
    return redirect('history')
