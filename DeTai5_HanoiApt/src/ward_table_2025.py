# -*- coding: utf-8 -*-
"""
Bảng đối chiếu tên do nhóm tổng hợp theo Nghị quyết 1656/NQ-UBTVQH15.
Nguồn: https://congbao.chinhphu.vn/van-ban/nghi-quyet-so-1656-nq-ubtvqh15-45110/56820.htm
Mỗi dòng liệt kê các tên cũ có thể liên quan đến đơn vị mới. Bảng tra tên
chưa thay thế ranh giới hành chính hoặc mã định danh gắn với địa chỉ.
"""
import re
import unicodedata

RAW = """
Phường Hoàn Kiếm|Hàng Bạc, Hàng Bồ, Hàng Buồm, Hàng Đào, Hàng Gai, Hàng Mã, Lý Thái Tổ, Cửa Đông, Cửa Nam, Điện Biên, Đồng Xuân, Hàng Bông, Hàng Trống, Tràng Tiền
Phường Cửa Nam|Hàng Bài, Phan Chu Trinh, Trần Hưng Đạo, Cửa Nam, Nguyễn Du, Phạm Đình Hổ, Hàng Bông, Hàng Trống, Tràng Tiền
Phường Ba Đình|Quán Thánh, Trúc Bạch, Cửa Nam, Điện Biên, Đội Cấn, Kim Mã, Ngọc Hà, Thụy Khuê, Cửa Đông, Đồng Xuân
Phường Ngọc Hà|Vĩnh Phúc, Liễu Giai, Cống Vị, Kim Mã, Ngọc Khánh, Nghĩa Đô, Đội Cấn, Ngọc Hà
Phường Giảng Võ|Cát Linh, Láng Hạ, Ngọc Khánh, Thành Công, Cống Vị, Kim Mã
Phường Hai Bà Trưng|Đồng Nhân, Phố Huế, Bạch Đằng, Lê Đại Hành, Nguyễn Du, Thanh Nhàn, Phạm Đình Hổ
Phường Vĩnh Tuy|Mai Động, Thanh Lương, Vĩnh Hưng, Vĩnh Tuy
Phường Bạch Mai|Bạch Mai, Bách Khoa, Quỳnh Mai, Minh Khai, Đồng Tâm, Lê Đại Hành, Phương Mai, Trương Định, Thanh Nhàn
Phường Đống Đa|Thịnh Quang, Quang Trung, Láng Hạ, Nam Đồng, Ô Chợ Dừa, Trung Liệt
Phường Kim Liên|Kim Liên, Khương Thượng, Nam Đồng, Phương Liên - Trung Tự, Trung Liệt, Phương Mai, Quang Trung
Phường Văn Miếu - Quốc Tử Giám|Khâm Thiên, Thổ Quan, Văn Chương, Điện Biên, Hàng Bột, Văn Miếu - Quốc Tử Giám, Cửa Nam, Lê Đại Hành, Nam Đồng, Nguyễn Du, Phương Liên - Trung Tự
Phường Láng|Láng Thượng, Láng Hạ, Ngọc Khánh
Phường Ô Chợ Dừa|Cát Linh, Điện Biên, Thành Công, Ô Chợ Dừa, Trung Liệt, Hàng Bột, Văn Miếu - Quốc Tử Giám
Phường Hồng Hà|Chương Dương, Phúc Tân, Phúc Xá, Nhật Tân, Phú Thượng, Quảng An, Thanh Lương, Tứ Liên, Yên Phụ, Bồ Đề, Ngọc Thụy, Bạch Đằng
Phường Lĩnh Nam|Lĩnh Nam, Thanh Trì, Trần Phú, Yên Sở, Thanh Lương
Phường Hoàng Mai|Giáp Bát, Hoàng Liệt, Hoàng Văn Thụ, Lĩnh Nam, Tân Mai, Thịnh Liệt, Tương Mai, Trần Phú, Vĩnh Hưng, Yên Sở
Phường Vĩnh Hưng|Vĩnh Hưng, Lĩnh Nam, Thanh Trì, Vĩnh Tuy
Phường Tương Mai|Giáp Bát, Phương Liệt, Mai Động, Minh Khai, Đồng Tâm, Trương Định, Hoàng Văn Thụ, Tân Mai, Tương Mai, Vĩnh Hưng
Phường Định Công|Định Công, Hoàng Liệt, Thịnh Liệt, Tân Triều, Thanh Liệt, Đại Kim, Giáp Bát
Phường Hoàng Liệt|Hoàng Liệt, Văn Điển, Tam Hiệp, Thanh Liệt, Đại Kim
Phường Yên Sở|Thịnh Liệt, Yên Sở, Tứ Hiệp, Hoàng Liệt, Trần Phú
Phường Thanh Xuân|Nhân Chính, Thanh Xuân Bắc, Thanh Xuân Trung, Thượng Đình, Trung Hòa, Trung Văn
Phường Khương Đình|Hạ Đình, Khương Đình, Khương Trung, Đại Kim, Tân Triều, Thanh Xuân Trung, Thượng Đình
Phường Phương Liệt|Khương Mai, Thịnh Liệt, Phương Liệt, Định Công, Khương Đình, Khương Trung
Phường Cầu Giấy|Dịch Vọng, Dịch Vọng Hậu, Quan Hoa, Mỹ Đình 1, Mỹ Đình 2, Yên Hòa
Phường Nghĩa Đô|Nghĩa Tân, Cổ Nhuế 1, Mai Dịch, Nghĩa Đô, Xuân La, Xuân Tảo, Dịch Vọng, Dịch Vọng Hậu, Quan Hoa
Phường Yên Hòa|Mễ Trì, Nhân Chính, Trung Hòa, Yên Hòa
Phường Tây Hồ|Bưởi, Phú Thượng, Xuân La, Nhật Tân, Quảng An, Tứ Liên, Yên Phụ, Nghĩa Đô, Thụy Khuê
Phường Phú Thượng|Đông Ngạc, Xuân La, Xuân Đỉnh, Xuân Tảo, Phú Thượng
Phường Tây Tựu|Minh Khai, Tây Tựu, Kim Chung
Phường Phú Diễn|Phú Diễn, Cổ Nhuế 1, Mai Dịch, Phúc Diễn
Phường Xuân Đỉnh|Xuân Đỉnh, Cổ Nhuế 1, Xuân La, Xuân Tảo
Phường Đông Ngạc|Đức Thắng, Cổ Nhuế 2, Thụy Phương, Minh Khai, Đông Ngạc, Xuân Đỉnh
Phường Thượng Cát|Liên Mạc, Thượng Cát, Minh Khai, Tây Tựu, Cổ Nhuế 2, Thụy Phương
Phường Từ Liêm|Cầu Diễn, Mễ Trì, Phú Đô, Mai Dịch, Mỹ Đình 1, Mỹ Đình 2
Phường Xuân Phương|Phương Canh, Xuân Phương, Đại Mỗ, Tây Mỗ, Vân Canh, Minh Khai, Phúc Diễn
Phường Tây Mỗ|Đại Mỗ, Dương Nội, An Khánh, Tây Mỗ
Phường Đại Mỗ|Dương Nội, Đại Mỗ, Mộ Lao, Mễ Trì, Nhân Chính, Trung Hòa, Phú Đô, Trung Văn
Phường Long Biên|Cự Khối, Phúc Đồng, Thạch Bàn, Bát Tràng, Long Biên, Bồ Đề, Gia Thụy
Phường Bồ Đề|Ngọc Lâm, Đức Giang, Gia Thụy, Thượng Thanh, Phúc Đồng, Ngọc Thụy, Bồ Đề, Long Biên
Phường Việt Hưng|Giang Biên, Phúc Đồng, Việt Hưng, Phúc Lợi, Gia Thụy, Đức Giang, Thượng Thanh
Phường Phúc Lợi|Thạch Bàn, Cổ Bi, Giang Biên, Việt Hưng, Phúc Lợi, Phúc Đồng
Phường Hà Đông|Phúc La, Vạn Phúc, Quang Trung, Đại Mỗ, Hà Cầu, La Khê, Văn Quán, Tân Triều, Mộ Lao
Phường Dương Nội|Dương Nội, Phú La, Yên Nghĩa, La Phù, Đại Mỗ, La Khê
Phường Yên Nghĩa|Đồng Mai, Yên Nghĩa
Phường Phú Lương|Phú Lãm, Kiến Hưng, Phú Lương, Cự Khê, Hữu Hòa
Phường Kiến Hưng|Kiến Hưng, Phú Lương, Quang Trung, Hà Cầu, Phú La
Xã Thanh Trì|Văn Điển, Ngũ Hiệp, Vĩnh Quỳnh, Yên Mỹ, Duyên Hà, Tứ Hiệp, Yên Sở
Xã Đại Thanh|Tam Hiệp, Hữu Hòa, Kiến Hưng, Văn Điển, Tả Thanh Oai, Vĩnh Quỳnh
Xã Nam Phù|Vạn Phúc, Liên Ninh, Ninh Sở, Đông Mỹ, Duyên Thái, Ngũ Hiệp, Yên Mỹ, Duyên Hà
Xã Ngọc Hồi|Ngọc Hồi, Duyên Thái, Đại Áng, Khánh Hà, Liên Ninh
Phường Thanh Liệt|Tả Thanh Oai, Đại Kim, Thanh Xuân Bắc, Hạ Đình, Văn Quán, Thanh Liệt, Tân Triều
Xã Gia Lâm|Dương Xá, Kiêu Kỵ, Trâu Quỳ, Thạch Bàn, Phú Sơn, Cổ Bi, Đa Tốn, Bát Tràng
Xã Thuận An|Dương Quang, Lệ Chi, Đặng Xá, Phú Sơn
Xã Bát Tràng|Kim Đức, Cự Khối, Thạch Bàn, Trâu Quỳ, Đa Tốn, Bát Tràng
Xã Phù Đổng|Yên Viên, Ninh Hiệp, Phù Đổng, Thiên Đức, Yên Thường, Cổ Bi, Đặng Xá
Xã Thư Lâm|Thụy Lâm, Vân Hà, Xuân Nộn, Đông Anh, Liên Hà, Dục Tú, Nguyên Khê, Uy Nỗ, Việt Hùng
Xã Đông Anh|Cổ Loa, Đông Hội, Mai Lâm, Đông Anh, Tàm Xá, Tiên Dương, Vĩnh Ngọc, Xuân Canh, Liên Hà, Dục Tú, Uy Nỗ, Việt Hùng
Xã Phúc Thịnh|Bắc Hồng, Nam Hồng, Vân Nội, Vĩnh Ngọc, Nguyên Khê, Xuân Nộn, Tiên Dương, Đông Anh
Xã Thiên Lộc|Võng La, Kim Chung, Đại Mạch, Kim Nỗ, Tiền Phong, Hải Bối
Xã Vĩnh Thanh|Tàm Xá, Xuân Canh, Vĩnh Ngọc, Kim Chung, Hải Bối, Kim Nỗ
Xã Hoài Đức|Trạm Trôi, Di Trạch, Đức Giang, Đức Thượng, Tây Tựu, Tân Lập, Kim Chung
Xã Dương Hòa|Cát Quế, Dương Liễu, Đắc Sở, Minh Khai, Yên Sở
Xã Sơn Đồng|Lại Yên, Sơn Đồng, Tiền Yên, An Khánh, Song Phương, Vân Côn, An Thượng, Vân Canh
Xã An Khánh|Đông La, Dương Nội, An Khánh, La Phù, Song Phương, Vân Côn, An Thượng
Xã Đan Phượng|Phùng, Đồng Tháp, Song Phượng, Thượng Mỗ, Đan Phượng
Xã Ô Diên|Hạ Mỗ, Tân Hội, Liên Hà, Hồng Hà, Liên Hồng, Liên Trung, Văn Khê, Tây Tựu, Tân Lập
Xã Liên Minh|Phương Đình, Trung Châu, Thọ Xuân, Thọ An, Hồng Hà, Tiến Thịnh
Xã Thượng Phúc|Tân Minh, Dũng Tiến, Quất Động, Nghiêm Xuyên, Nguyễn Trãi
Xã Thường Tín|Thường Tín, Tiền Phong, Hiền Giang, Hòa Bình, Nhị Khê, Văn Bình, Văn Phú, Đại Áng, Khánh Hà
Xã Chương Dương|Chương Dương, Lê Lợi, Thắng Lợi, Tự Nhiên, Tô Hiệu, Vạn Nhất
Xã Hồng Vân|Hà Hồi, Hồng Vân, Liên Phương, Vân Tảo, Duyên Thái, Ninh Sở, Đông Mỹ
Xã Phú Xuyên|Phú Minh, Phú Xuyên, Hồng Thái, Minh Cường, Nam Phong, Nam Tiến, Quang Hà, Văn Tự, Tô Hiệu, Vạn Nhất
Xã Phượng Dực|Hoàng Long, Hồng Minh, Phú Túc, Văn Hoàng, Phượng Dực
Xã Chuyên Mỹ|Tân Dân, Châu Can, Phú Yên, Vân Từ, Chuyên Mỹ
Xã Đại Xuyên|Bạch Hạ, Khai Thái, Minh Tân, Phúc Tiến, Quang Lãng, Tri Thủy, Đại Xuyên
Xã Thanh Oai|Kim Bài, Đỗ Động, Kim An, Phương Trung, Thanh Mai, Kim Thư
Xã Bình Minh|Bích Hòa, Bình Minh, Cao Viên, Thanh Cao, Lam Điền, Cự Khê, Phú Lương
Xã Tam Hưng|Mỹ Hưng, Thanh Thùy, Thanh Văn, Tam Hưng
Xã Dân Hòa|Cao Xuân Dương, Hồng Dương, Liên Châu, Tân Ước, Dân Hòa
Xã Vân Đình|Vân Đình, Cao Sơn Tiến, Phương Tú, Tảo Dương Văn
Xã Ứng Thiên|Hoa Viên, Liên Bạt, Quảng Phú Cầu, Trường Thịnh
Xã Hòa Xá|Hòa Phú, Thái Hòa, Bình Lưu Quang, Phù Lưu
Xã Ứng Hòa|Đại Cường, Đại Hùng, Đông Lỗ, Đồng Tân, Kim Đường, Minh Đức, Trầm Lộng, Trung Tú
Xã Mỹ Đức|Đại Nghĩa, An Phú, Đại Hưng, Hợp Thanh, Phù Lưu Tế
Xã Hồng Sơn|Phùng Xá, An Mỹ, Hợp Tiến, Lê Thanh, Xuy Xá, Hồng Sơn
Xã Phúc Sơn|Mỹ Xuyên, Phúc Lâm, Thượng Lâm, Tuy Lai, Đồng Tâm
Xã Hương Sơn|An Tiến, Hùng Tiến, Vạn Tín, Hương Sơn
Phường Chương Mỹ|Biên Giang, Chúc Sơn, Đại Yên, Ngọc Hòa, Phụng Châu, Tiên Phương, Thuỵ Hương, Đồng Mai
Xã Phú Nghĩa|Đông Phương Yên, Đông Sơn, Thanh Bình, Trung Hòa, Trường Yên, Phú Nghĩa
Xã Xuân Mai|Xuân Mai, Nam Phương Tiến, Thủy Xuân Tiên, Tân Tiến
Xã Trần Phú|Hoàng Văn Thụ, Hữu Văn, Mỹ Lương, Trần Phú, Đồng Tâm, Tân Tiến
Xã Hòa Phú|Hòa Phú, Đồng Lạc, Hồng Phú, Thượng Vực, Văn Võ, Kim Thư
Xã Quảng Bị|Hoàng Diệu, Hợp Đồng, Quảng Bị, Tốt Động, Lam Điền
Xã Minh Châu|Minh Châu, Tây Đằng, Chu Minh
Xã Quảng Oai|Cam Thượng, Đông Quang, Tiên Phong, Thụy An, Tây Đằng, Chu Minh
Xã Vật Lại|Thái Hòa, Phú Sơn, Đồng Thái, Phú Châu, Vật Lại
Xã Cổ Đô|Phú Cường, Cổ Đô, Phong Vân, Phú Hồng, Phú Đông, Vạn Thắng
Xã Bất Bạt|Thuần Mỹ, Tòng Bạt, Sơn Đà, Cẩm Lĩnh, Minh Quang
Xã Suối Hai|Ba Trại, Tản Lĩnh, Thụy An, Cẩm Lĩnh
Xã Ba Vì|Ba Vì, Khánh Thượng, Minh Quang
Xã Yên Bài|Vân Hòa, Yên Bài, Thạch Hòa
Phường Sơn Tây|Ngô Quyền, Phú Thịnh, Viên Sơn, Đường Lâm, Trung Hưng, Sơn Lộc, Thanh Mỹ
Phường Tùng Thiện|Xuân Khanh, Trung Sơn Trầm, Xuân Sơn, Trung Hưng, Sơn Lộc, Thanh Mỹ
Xã Đoài Phương|Kim Sơn, Sơn Đông, Cổ Đông
Xã Phúc Thọ|Phúc Thọ, Long Thượng, Phúc Hòa, Phụng Thượng, Tích Lộc, Trạch Mỹ Lộc
Xã Phúc Lộc|Nam Hà, Sen Phương, Vân Phúc, Võng Xuyên, Xuân Đình
Xã Hát Môn|Tam Hiệp, Hiệp Thuận, Liên Hiệp, Ngọc Tảo, Tam Thuấn, Thanh Đa, Hát Môn
Xã Thạch Thất|Liên Quan, Cẩm Yên, Đại Đồng, Kim Quan, Lại Thượng, Phú Kim
Xã Hạ Bằng|Cần Kiệm, Đồng Trúc, Bình Yên, Hạ Bằng, Tân Xã, Phú Cát
Xã Tây Phương|Phùng Xá, Hương Ngải, Lam Sơn, Thạch Xá, Quang Trung, Quốc Oai, Ngọc Liệp, Phượng Sơn
Xã Hòa Lạc|Tiến Xuân, Thạch Hòa, Cổ Đông, Bình Yên, Hạ Bằng, Tân Xã
Xã Yên Xuân|Đông Xuân, Yên Bình, Yên Trung, Tiến Xuân, Thạch Hòa
Xã Quốc Oai|Thạch Thán, Sài Sơn, Ngọc Mỹ, Quốc Oai, Phượng Sơn
Xã Hưng Đạo|Cộng Hoà, Đồng Quang, Hưng Đạo
Xã Kiều Phú|Cấn Hữu, Liệp Nghĩa, Tuyết Nghĩa, Ngọc Liệp, Quang Trung, Ngọc Mỹ
Xã Phú Cát|Đông Yên, Hoà Thạch, Phú Mãn, Phú Cát
Xã Mê Linh|Tráng Việt, Tiền Phong, Văn Khê, Mê Linh, Đại Thịnh, Hồng Hà, Liên Hà, Liên Hồng, Liên Trung, Đại Mạch
Xã Yên Lãng|Chu Phan, Hoàng Kim, Liên Mạc, Thạch Đà, Văn Khê, Tiến Thịnh, Trung Châu, Thọ Xuân, Thọ An, Hồng Hà
Xã Tiến Thắng|Tam Đồng, Tiến Thắng, Tự Lập, Đại Thịnh, Kim Hoa, Thanh Lâm, Văn Khê, Thạch Đà
Xã Quang Minh|Chi Đông, Quang Minh, Mê Linh, Tiền Phong, Đại Thịnh, Kim Hoa, Thanh Lâm
Xã Sóc Sơn|Sóc Sơn, Tân Minh, Đông Xuân, Phù Lỗ, Phù Linh, Tiên Dược, Mai Đình, Phú Minh, Quang Tiến
Xã Đa Phúc|Bắc Phú, Đức Hoà, Kim Lũ, Tân Hưng, Việt Long, Xuân Giang, Xuân Thu
Xã Nội Bài|Phú Cường, Hiền Ninh, Thanh Xuân, Mai Đình, Phú Minh, Quang Tiến
Xã Trung Giã|Bắc Sơn, Hồng Kỳ, Nam Sơn, Trung Giã
Xã Kim Anh|Tân Dân, Minh Phú, Minh Trí
"""


def norm(s) -> str:
    """Chuẩn hóa tên để so khớp: NFC, bỏ tiền tố Phường/Xã/TT, thường hóa, gọn khoảng trắng."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s)).strip().lower()
    s = re.sub(r"^(phường|xã|thị trấn|p\.|x\.|tt\.)\s+", "", s)
    s = s.replace("thuỵ", "thụy").replace("hoà", "hòa")   # chuẩn hóa kiểu dấu
    return re.sub(r"\s+", " ", s)


# new_name -> [old names]
NEW_TO_OLD = {}
for _line in RAW.strip().splitlines():
    _new, _old = _line.split("|")
    NEW_TO_OLD[_new.strip()] = [o.strip() for o in _old.split(",") if o.strip()]

_OLD_TO_NEW = {}
for _new, _olds in NEW_TO_OLD.items():
    for _o in _olds:
        _OLD_TO_NEW.setdefault(norm(_o), []).append(_new)


_NEW_NORM = {norm(n): n for n in NEW_TO_OLD}


def canonical_new_name(value):
    return _NEW_NORM.get(norm(value))


def map_old_to_new(old_ward):
    """Trả về tên khi bảng tra cho một ứng viên, cùng trạng thái đối chiếu."""
    key = norm(old_ward)
    if not key:
        return None, "unmatched"
    cands = _OLD_TO_NEW.get(key)
    if not cands:
        if key in _NEW_NORM:
            return _NEW_NORM[key], "already_new"
        return None, "unmatched"
    if len(cands) == 1:
        return cands[0], "unique"
    return None, "ambiguous"
