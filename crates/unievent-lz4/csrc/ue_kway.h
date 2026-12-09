#define UE_N(x) UE_CAT(x, UE_SFX)

UE_ATTR static inline void UE_N(ue_wide)(uint8_t* op, const uint8_t* m, size_t off, size_t len)
{
#if UE_W512
    if (off >= 64) {
        for (size_t i = 0; i < len; i += 64) _mm512_storeu_si512((void*)(op + i), _mm512_loadu_si512((const void*)(m + i)));
        return;
    }
    if (off >= 32) {
        for (size_t i = 0; i < len; i += 32) _mm256_storeu_si256((__m256i*)(op + i), _mm256_loadu_si256((const __m256i*)(m + i)));
        return;
    }
#endif
    for (size_t i = 0; i < len; i += 16) memcpy(op + i, m + i, 16);
}

UE_ATTR static void UE_N(ue_copy_match)(uint8_t* op, size_t off, size_t len)
{
    if (!off) { memset(op, 0, len); return; }
    if (off >= 16) { UE_N(ue_wide)(op, op - off, off, len); return; }
    for (size_t i = 0; i < len; i++) op[i] = op[i - off];
}

UE_ATTR static inline int UE_N(ue_long_match)(const uint8_t** ipp, uint8_t** opp, const uint8_t* iend, const uint8_t* oend, unsigned off)
{
    const uint8_t* e = *ipp;
    const uint8_t* lim = iend - 4;
    size_t x = 15;
    unsigned s;
    do {
        if (e >= lim) return 0;
        s = *e++;
        x += s;
    } while (s == 255);
    size_t len = x + 4;
    uint8_t* op = *opp;
    if (op + len + 64 > oend - 12) return 0;
    UE_N(ue_wide)(op, op - off, off, len);
    *ipp = e;
    *opp = op + len;
    return 1;
}

UE_ATTR static int UE_N(ue_slow_one)(ue_st* s)
{
    const uint8_t *ip = s->ip, *iend = s->iend;
    uint8_t *op = s->op, *oend = s->oend;
    size_t len, ml, off;
    if (ip >= iend) return -1;
    unsigned tok = *ip++;
    len = tok >> 4;
    if (len != 15 && ip < iend - 16 && op <= oend - 32) {
        memcpy(op, ip, 16);
        op += len;
        ip += len;
        ml = tok & 15;
        off = ue_u16(ip);
        ip += 2;
        s->zeros += off == 0;
        if (ml != 15 && off >= 8 && (size_t)(op - s->low) >= off) {
            UE_N(ue_copy_match)(op, off, ml + 4);
            s->ip = ip;
            s->op = op + ml + 4;
            return 0;
        }
    } else {
        if (len == 15) {
            size_t e;
            if (ue_more(&ip, iend - 15, 1, &e)) return -1;
            len += e;
        }
        if ((size_t)(oend - op) < 12 || len > (size_t)(oend - op) - 12 || (size_t)(iend - ip) < 8 || len > (size_t)(iend - ip) - 8) {
            if (len != (size_t)(iend - ip) || len > (size_t)(oend - op)) return -1;
            memmove(op, ip, len);
            s->op = op + len;
            s->ip = iend;
            return 1;
        }
        memmove(op, ip, len);
        ip += len;
        op += len;
        off = ue_u16(ip);
        ip += 2;
        s->zeros += off == 0;
        ml = tok & 15;
    }
    if (ml == 15) {
        size_t e;
        if (ue_more(&ip, iend - 4, 0, &e)) return -1;
        ml += e;
    }
    size_t L = ml + 4;
    if ((size_t)(op - s->low) < off) return -1;
    if (L > (size_t)(oend - op) || (size_t)(oend - op) - L < 5) return -1;
    UE_N(ue_copy_match)(op, off, L);
    s->op = op + L;
    s->ip = ip;
    return 0;
}

UE_ATTR static void UE_N(ue_open)(ue_st* s)
{
    const ue_blk* b = &s->job->blk[s->blk];
    size_t o = (size_t)(s->op - s->base);
    s->ip = b->src;
    s->iend = b->src + b->len;
    s->bstart = s->op;
    s->oend = s->op + s->job->max;
    s->low = s->job->linked ? s->op - (o < 65536 ? o : 65536) : s->op;
    s->ilim = b->len > 40 ? s->iend - 20 : b->src;
    s->olim = s->oend - 64;
}

UE_ATTR static int UE_N(ue_raws)(ue_st* s)
{
    ue_job* j = s->job;
    while (s->blk < j->nblk && j->blk[s->blk].raw) {
        memcpy(s->op, j->blk[s->blk].src, j->blk[s->blk].len);
        s->op += j->blk[s->blk].len;
        s->blk++;
    }
    if (s->blk < j->nblk) { UE_N(ue_open)(s); return 1; }
    j->len = (int64_t)(s->op - s->base);
    j->zeros = s->zeros;
    return 0;
}

UE_ATTR static int UE_N(ue_take)(ue_st* s, ue_ctx* c)
{
    while (c->next < c->n) {
        ue_job* j = &c->jobs[c->next++];
        s->job = j;
        s->base = s->op = j->out;
        s->blk = 0;
        s->zeros = 0;
        if (UE_N(ue_raws)(s)) return 1;
    }
    s->job = NULL;
    s->ip = s->ilim = NULL;
    s->op = (uint8_t*)1;
    s->olim = NULL;
    return 0;
}

UE_ATTR static int UE_N(ue_handle)(ue_st* s, ue_ctx* c)
{
    if (!s->job) return 0;
    int r = UE_N(ue_slow_one)(s);
    if (r < 0) {
        s->job->len = -1;
        return UE_N(ue_take)(s, c);
    }
    if (r == 1) {
        if (s->op == s->bstart) {
            s->job->len = -1;
            return UE_N(ue_take)(s, c);
        }
        s->blk++;
        if (!UE_N(ue_raws)(s)) return UE_N(ue_take)(s, c);
    }
    return 1;
}

#define UE_DECL(j) const uint8_t *ip##j = s[j].ip, *il##j = s[j].ilim, *ie##j = s[j].iend; uint8_t *op##j = s[j].op, *ol##j = s[j].olim, *oe##j = s[j].oend, *lo##j = s[j].low;
#define UE_LOAD(j) do { ip##j = s[j].ip; il##j = s[j].ilim; ie##j = s[j].iend; op##j = s[j].op; ol##j = s[j].olim; oe##j = s[j].oend; lo##j = s[j].low; } while (0)
#define UE_STEP(j) do { \
    if (__builtin_expect(ip##j < il##j && op##j <= ol##j, 1)) { \
        unsigned tok_ = *ip##j, ll_ = tok_ >> 4, ml_ = tok_ & 15; \
        if (__builtin_expect(ll_ != 15, 1)) { \
            uint64_t q_, r_; \
            memcpy(&q_, ip##j + 1, 8); memcpy(&r_, ip##j + 9, 8); memcpy(op##j, &q_, 8); memcpy(op##j + 8, &r_, 8); \
            const uint8_t* i2_ = ip##j + 1 + ll_; uint8_t* o2_ = op##j + ll_; \
            unsigned off_ = ue_u16(i2_); const uint8_t* m_ = o2_ - off_; \
            if (__builtin_expect(off_ >= 16 && m_ >= lo##j, 1)) { \
                if (__builtin_expect(ml_ != 15, 1)) { \
                    uint64_t a_, b_; \
                    memcpy(&a_, m_, 8); memcpy(o2_, &a_, 8); memcpy(&b_, m_ + 8, 8); memcpy(o2_ + 8, &b_, 8); \
                    if (ml_ > 12) { memcpy(&a_, m_ + 16, 8); memcpy(o2_ + 16, &a_, 8); } \
                    ip##j = i2_ + 2; op##j = o2_ + ml_ + 4; break; \
                } \
                const uint8_t* i3_ = i2_ + 2; uint8_t* o3_ = o2_; \
                if (UE_N(ue_long_match)(&i3_, &o3_, ie##j, oe##j, off_)) { ip##j = i3_; op##j = o3_; break; } \
            } \
        } \
    } \
    s[j].ip = ip##j; s[j].op = op##j; live &= UE_N(ue_handle)(&s[j], c); UE_LOAD(j); \
} while (0)

UE_ATTR static void UE_N(ue_run)(ue_ctx* c)
{
    ue_st s[3];
    int k = 0;
    memset(s, 0, sizeof s);
    while (k < 3 && UE_N(ue_take)(&s[k], c)) k++;
    while (k == 3) {
        int live = 1;
        UE_DECL(0) UE_DECL(1) UE_DECL(2)
        while (live) { UE_STEP(0); UE_STEP(1); UE_STEP(2); }
        s[0].ip = ip0; s[0].op = op0; s[1].ip = ip1; s[1].op = op1; s[2].ip = ip2; s[2].op = op2;
        int m = 0;
        for (int i = 0; i < 3; i++) if (s[i].job) s[m++] = s[i];
        k = m;
    }
    while (k == 2) {
        int live = 1;
        UE_DECL(0) UE_DECL(1)
        while (live) { UE_STEP(0); UE_STEP(1); }
        s[0].ip = ip0; s[0].op = op0; s[1].ip = ip1; s[1].op = op1;
        int m = 0;
        for (int i = 0; i < 2; i++) if (s[i].job) s[m++] = s[i];
        k = m;
    }
    if (k == 1) {
        int live = 1;
        UE_DECL(0)
        while (live) { UE_STEP(0); }
    }
}

#undef UE_DECL
#undef UE_LOAD
#undef UE_STEP
#undef UE_N
