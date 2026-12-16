// Event-only memory for tgbn-reddit. Called once per completed day and once per query batch.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numeric>
#include <vector>

namespace {
constexpr int N = 698, M = 5, DAY = 86400;
constexpr float half_life[M] = {2, 7, 21, 60, 180};
struct Edge {
    int32_t t;
    uint16_t u, i;
};
static_assert(sizeof(Edge) == 8);
struct Moments {
    float count = 0, days = 0, share = 0, mass = 0;
    void add(float a, float c, float s) {
        count = count * a + c;
        days = days * a + 1;
        share = share * a + s;
        mass = mass * a + std::sqrt(c * s);
    }
    void accumulate(float a, const Moments &x) {
        count += a * x.count;
        days += a * x.days;
        share += a * x.share;
        mass += a * x.mass;
    }
};
struct Pair {
    int item = 0, total = 0, first = 0, last = -1, prev = -1, latest = 0, prior = 0;
    int n = 0, nmax = 0, active = 0, last_active = 0, runs = 0, streak = 0, before = 0;
    float shares = 0, square = 0, active_mass = 0;
    int weekday[7] = {};
    uint32_t recent = 0;
    Moments w[M];
    // Per-day scratch, reset after assimilation.
    int pending = 0, now = 0;
};
struct Profile {
    std::deque<Pair> pairs;
    std::vector<int> today;
    int first = -1, last = -1, latest = 0, total = 0, active = 0, end_n = 0;
    float activity[M] = {};
};
struct Pop {
    float freq[M] = {}, visits[M] = {}, fresh[M] = {};
    int n = 0, v = 0, f = 0, since = -1, last_n = 0;
};
struct Memory {
    std::vector<Profile> user;
    std::vector<int> index;
    Pop pop[N];
    std::array<int, N> popular;
    float decay[4096][M];
    int day = -1, ts = 0;
    explicit Memory(int users) : user(users), index(users * N, -1) {
        for (int d = 0; d < 4096; d++)
            for (int j = 0; j < M; j++)
                decay[d][j] = std::exp2(-d / half_life[j]);
        std::iota(popular.begin(), popular.end(), 0);
    }

    void update(const Edge *edges, int size, int t) {
        day++;
        ts = t;
        std::vector<int> changed;
        for (int k = 0; k < size; k++) {
            const Edge &e = edges[k];
            Profile &u = user[e.u];
            int &pos = index[e.u * N + e.i];
            if (pos < 0) {
                pos = int(u.pairs.size());
                u.pairs.emplace_back();
                u.pairs.back().item = e.i;
            }
            Pair &p = u.pairs[pos];
            if (u.today.empty()) {
                changed.push_back(e.u);
                u.end_n = 0;
            }
            if (!p.pending)
                u.today.push_back(pos);
            p.pending++;
            p.now = e.t;
            u.end_n++;
            u.latest = e.t;
        }
        for (int id : changed) {
            Profile &u = user[id];
            if (u.first < 0)
                u.first = day;
            u.active++;
            for (int j = 0; j < M; j++)
                u.activity[j] = decay[day - u.last][j] * u.activity[j] + 1;
            u.total += u.end_n;
            u.last = day;
            for (int pos : u.today) {
                Pair &p = u.pairs[pos];
                Pop &b = pop[p.item];
                int c = p.pending;
                int gap = day - p.last;
                float s = float(c) / u.end_n;
                if (!p.n) {
                    p.first = day;
                    b.f++;
                }
                b.n++;
                b.v += c;
                p.prev = p.last;
                p.last = day;
                p.prior = p.latest;
                p.latest = p.now;
                p.total += c;
                p.nmax = std::max(p.nmax, c);
                p.active++;
                p.before = p.n;
                p.n = c;
                p.weekday[day % 7]++;
                p.shares += s;
                p.square += c * float(c);
                if (gap > 1 || p.active == 1) {
                    p.runs++;
                    p.streak = 0;
                }
                p.streak++;
                p.active_mass =
                    p.active_mass * decay[u.active - p.last_active][1] + std::sqrt(c * s);
                p.last_active = u.active;
                p.recent = (gap >= 32 ? 0u : p.recent << gap) | 1u;
                for (int j = 0; j < M; j++)
                    p.w[j].add(decay[gap][j], c, s);
                p.pending = 0;
            }
            u.today.clear();
        }
        for (auto &b : pop) {
            if (b.n && b.since < 0)
                b.since = day;
            for (int j = 0; j < M; j++) {
                b.freq[j] = b.freq[j] * decay[1][j] + b.n;
                b.visits[j] = b.visits[j] * decay[1][j] + b.v;
                b.fresh[j] = b.fresh[j] * decay[1][j] + b.f;
            }
            b.last_n = b.n;
            b.n = b.v = b.f = 0;
        }
        std::sort(popular.begin(), popular.end(), [&](int a, int b) {
            return pop[a].freq[1] != pop[b].freq[1] ? pop[a].freq[1] > pop[b].freq[1] : a < b;
        });
    }
    struct Pick {
        float score;
        int item;
    };
    void rank(int uid, int k, uint16_t *items, float *x, int columns) {
        const Profile &u = user[uid];
        Moments sum[M];
        float total_pop = 0;
        std::array<Pick, N> pool;
        int size = 0;
        for (const auto &p : u.pairs) {
            const auto &a = decay[day - p.last];
            for (int j = 0; j < M; j++)
                sum[j].accumulate(a[j], p.w[j]);
        }
        for (const auto &b : pop)
            total_pop += b.freq[1];
        auto popularity = [&](int i) { return pop[i].freq[1] / std::max(total_pop, 1.f); };
        auto priority = [&](int i) {
            float score = 0.075f * popularity(i);
            int pos = index[uid * N + i];
            if (pos >= 0) {
                auto &p = u.pairs[pos];
                auto &a = decay[day - p.last];
                const float weights[] = {0.11f, 0.21f, 0.24f, 0.24f, 0.20f};
                for (int j = 0; j < M; j++) {
                    float m = p.w[j].mass * a[j] / (sum[j].mass + .2f);
                    float d = p.w[j].days * a[j] / (sum[j].days + .2f);
                    score += weights[j] * (.6f * m + .4f * d);
                }
            }
            return score;
        };
        for (const auto &p : u.pairs)
            pool[size++] = {priority(p.item), p.item};
        int added = 0;
        for (int i : popular) {
            if (index[uid * N + i] < 0) {
                pool[size++] = {priority(i), i};
                if (++added == k)
                    break;
            }
        }
        std::partial_sort(pool.begin(), pool.begin() + k, pool.begin() + size,
                          [](const Pick &a, const Pick &b) {
                              return a.score != b.score ? a.score > b.score : a.item < b.item;
                          });
        for (int r = 0; r < k; r++) {
            int i = pool[r].item;
            items[r] = i;
            if (!x)
                continue;
            int pos = index[uid * N + i];
            static const Pair empty;
            const Pair &p = pos >= 0 ? u.pairs[pos] : empty;
            const Pop &b = pop[i];
            int age = day - p.last;
            auto &a = decay[age];
            uint32_t recent = age >= 32 ? 0u : p.recent << age;
            auto div = [](float v, float w) { return v / std::max(w, 1.e-15f); };
            int f = 0;
            float *row = x + r * columns;
            auto add = [&](float v) {
                if (f < columns)
                    row[f] = v;
                f++;
            };
            add(pool[r].score);
            add(r);
            add(div(pool[r].score, pool[0].score));
            add(pool[0].score);
            add(u.active);
            add(u.total);
            add(u.pairs.size());
            add(day - u.first);
            add(day - u.last);
            add(u.end_n);
            add(div(u.total, u.active));
            add(div(u.active, day - u.first + 1));
            add(u.latest ? (ts - u.latest) / 3600.f : 1.e5f);
            add(p.active);
            add(p.total);
            add(p.nmax);
            add(div(p.total, p.active));
            add(div(p.shares, p.active));
            add(div(p.square, p.total));
            add(p.streak);
            add(p.runs);
            add(div(p.active, u.active));
            add(div(p.total, u.total));
            add(p.active ? age : 4096);
            add(p.active ? day - p.first : 4096);
            add(p.prev >= 0 ? p.last - p.prev : 4096);
            add(p.n);
            add(p.before);
            add(p.active ? u.active - p.last_active : 4096);
            add(p.active ? (ts - p.latest) / 3600.f : 1.e5f);
            add(p.active ? (u.latest - p.latest) / 3600.f : 1.e5f);
            add(p.latest == u.latest && p.latest > 0);
            add(p.active_mass * decay[u.active - p.last_active][1]);
            add(__builtin_popcount(recent & 7u));
            add(__builtin_popcount(recent & 127u));
            add(__builtin_popcount(recent & 16383u));
            add(__builtin_popcount(recent));
            for (int h = 0; h < 7; h++)
                add(p.weekday[(day + h) % 7]);
            for (int j = 0; j < M; j++) {
                auto &m = p.w[j];
                float act = u.activity[j] * decay[day - u.last][j];
                add(act);
                add(m.count * a[j]);
                add(m.days * a[j]);
                add(div(m.count * a[j], sum[j].count));
                add(div(m.days * a[j], act));
                add(div(m.mass * a[j], sum[j].mass));
                add(div(m.share * a[j], act));
            }
            add(popularity(i));
            add(b.last_n);
            add(day - b.since);
            for (int j : {0, 1, 3}) {
                add(b.freq[j]);
                add(b.fresh[j]);
                add(div(b.fresh[j], b.freq[j]));
                add(div(b.visits[j], b.freq[j]));
            }
            add(div(b.freq[0], b.freq[2]));
            add(div(b.freq[1], b.freq[4]));
            add(div(b.fresh[0], b.fresh[2]));
            add(div(b.fresh[1], b.fresh[4]));
            if (f != columns)
                row[0] = NAN;
        }
    }
};
} // namespace
extern "C" {
void *create(int users) { return new Memory(users); }
void destroy(Memory *m) { delete m; }
int update(Memory *m, const Edge *e, int n, int t) {
    if (m->day >= 4093 || (m->ts && t != m->ts + DAY))
        return -1;
    for (int i = 0; i < n; i++)
        if (e[i].t >= t || e[i].t < m->ts || e[i].u >= m->user.size() || e[i].i >= N ||
            (i && e[i].t < e[i - 1].t))
            return -2;
    m->update(e, n, t);
    return 0;
}
int rank_users(Memory *m, const uint16_t *users, int n, int k, uint16_t *items, float *x,
               int cols) {
    if (k < 10 || k > N || m->day < 0 || cols <= 0)
        return -1;
    for (int j = 0; j < n; j++) {
        if (users[j] >= m->user.size())
            return -2;
        m->rank(users[j], k, items + j * k, x ? x + j * k * cols : nullptr, cols);
    }
    return 0;
}
}
