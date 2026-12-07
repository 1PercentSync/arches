#pragma once
#include <cstdint>

//FP32 to FP16 bit pattern, round to nearest even (M2.6c). Integer operations plus one FP32 add for results in
//the FP16 subnormal range, so it runs on cores without FP16 instructions (the kernels target rv64imaf). Overflow
//gives infinity, NaN gives the quiet NaN 0x7e00. Same method as F. Giesen's float_to_half_fast3_rtne.
inline uint16_t fp32_to_fp16(float value)
{
	union Bits { float f; uint32_t u; };
	Bits x; x.f = value;
	const uint32_t sign = x.u & 0x80000000u;
	x.u ^= sign;
	uint32_t half;
	if(x.u >= (127u + 16u) << 23) //|value| >= 65536, infinity or NaN
		half = x.u > 255u << 23 ? 0x7e00u : 0x7c00u;
	else if(x.u < 113u << 23) //|value| < 2^-14: FP16 subnormal or zero
	{
		//Adding 0.5 aligns the 10 result bits at the bottom of the mantissa; the FP32 add rounds to nearest even.
		Bits magic; magic.u = 126u << 23;
		x.f += magic.f;
		half = x.u - magic.u;
	}
	else
	{
		const uint32_t odd = (x.u >> 13) & 1; //ties go to the even neighbour
		x.u += (uint32_t(15 - 127) << 23) + 0xfffu + odd;
		half = x.u >> 13; //a carry out of the mantissa raises the exponent, up to infinity at 65520
	}
	return uint16_t(half | (sign >> 16));
}
