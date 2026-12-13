"""上行链路的数值计算。功率用 W，带宽用 Hz，数据量用 bit。"""
import math


def upload_delay_s(data_bits, rate_bps):
    """V2R、V2U 和 V2C 都按本次实际分配的速率计算上传秒数。"""
    if not math.isfinite(rate_bps) or rate_bps <= 0:
        raise ValueError("上传速率必须为有限正数")
    delay = data_bits / rate_bps
    if not math.isfinite(delay) or delay <= 0:
        raise ValueError("上传时延必须为有限正数")
    return delay


def band_quality(signal_w, density_w_per_hz, bandwidth_hz):
    """接入判定用全带宽，实际传输用分配后的子带宽。"""
    noise_w = density_w_per_hz * bandwidth_hz
    if not math.isfinite(noise_w) or noise_w <= 0:
        raise ValueError("接收噪声功率必须为有限正数")
    sinr = signal_w / noise_w
    if not math.isfinite(sinr) or sinr <= 0:
        raise ValueError("上行信噪比必须为有限正数")
    return noise_w, sinr


def orthogonal_rate(signal_w, density_w_per_hz, bandwidth_hz, count, efficiency_cap):
    """同一接收端正交等分带宽。独占链路取 count=1。"""
    if type(count) is not int or count < 1:
        raise ValueError("接收节点的车辆数必须为正整数")
    share = bandwidth_hz / count
    # 防止浮点舍入导致各子带之和超过节点总带宽。
    if share * count > bandwidth_hz:
        share = math.nextafter(share, 0.0)
    noise_w, sinr = band_quality(signal_w, density_w_per_hz, share)
    efficiency = math.log1p(sinr) / math.log(2.0)
    if efficiency_cap is not None:
        efficiency = min(efficiency, efficiency_cap)
    rate_bps = share * efficiency
    if not math.isfinite(rate_bps) or rate_bps <= 0:
        raise ValueError("边缘上行速率必须为有限正数")
    return share, noise_w, sinr, rate_bps
