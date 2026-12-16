// Previous-label forecasting. A whole timestamp is observed only after all predictions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numeric>
#include <vector>

namespace {
constexpr int N = 698, D = 2048, H = 5, DAY = 86400;
constexpr float half[H] = {1.5f, 5, 14, 42, 126};
struct Row {
    int32_t t;
    uint16_t u, i;
    float y;
};
static_assert(sizeof(Row) == 12);
struct Trace {
    float share = 0, days = 0, root = 0;
    void update(float factor, float y) {
        share = share * factor + y;
        days = days * factor + 1;
        root = root * factor + std::sqrt(y);
    }
};
struct Habit {
    int item = 0, first = 0, last = -1, prior = -1, count = 0, streak = 0, runs = 0, active = 0;
    float latest = 0, previous = 0, sum = 0, squares = 0, peak = 0, active_short = 0,
          active_long = 0;
    float ema = 0, weekday[7] = {};
    int weekday_n[7] = {};
    uint32_t recent = 0;
    Trace trace[H];
};
struct User {
    std::deque<Habit> habits;
    int first = -1, last = -1, active = 0, labels = 0, latest_size = 0, wd[7] = {};
    float activity[H] = {}, variety[H] = {};
};
struct Audience {
    int first = -1, last_n = 0, n = 0, fresh = 0;
    float mass = 0, reach[H] = {}, newcomers[H] = {}, volume[H] = {};
};
float ratio(float x, float y) { return x / std::max(y, 1.e-12f); }
struct Forecast {
    std::vector<User> users;
    std::vector<int> index;
    Audience community[N];
    std::array<int, N> popular;
    // co[i,j] is decayed total share of j among feedback vectors containing i.
    std::vector<float> co = std::vector<float>(N * N);
    float decay[D][H], ema_decay[D];
    int day = 0, ts = 0;
    explicit Forecast(int n) : users(n), index(n * N, -1) {
        for (int d = 0; d < D; d++) {
            for (int h = 0; h < H; h++)
                decay[d][h] = std::exp2(-d / half[h]);
            ema_decay[d] = std::pow(6.f / 7, d);
        }
        std::iota(popular.begin(), popular.end(), 0);
    }
    int observe(const Row *rows, int n, int t) {
        if (day >= D - 2 || (ts && t != ts + DAY))
            return -1;
        for (int a = 0; a < n; a++) {
            auto &r = rows[a];
            if (r.t != t || r.u >= users.size() || r.i >= N || !(r.y > 0 && r.y <= 1))
                return -2;
        }
        ts = t;
        for (float &v : co)
            v *= decay[1][3];
        std::vector<int> head(users.size(), -1), next(n, -1);
        for (int a = 0; a < n; a++) {
            next[a] = head[rows[a].u];
            head[rows[a].u] = a;
        }
        for (int a = 0; a < n; a++) {
            float *links = &co[rows[a].i * N];
            for (int b = head[rows[a].u]; b >= 0; b = next[b])
                links[rows[b].i] += rows[b].y;
        }
        for (int a = 0; a < n; a++) {
            const auto &r = rows[a];
            User &u = users[r.u];
            if (u.last != day) {
                if (!u.active)
                    u.first = day;
                for (int h = 0; h < H; h++) {
                    float factor = decay[day - u.last][h];
                    u.activity[h] = u.activity[h] * factor + 1;
                    u.variety[h] *= factor;
                }
                u.active++;
                u.wd[day % 7]++;
                u.last = day;
                u.latest_size = 0;
            }
            u.latest_size++;
            u.labels++;
            for (auto &v : u.variety)
                v++;
            Audience &b = community[r.i];
            int &pos = index[r.u * N + r.i];
            if (pos < 0) {
                pos = int(u.habits.size());
                u.habits.emplace_back();
                u.habits.back().item = r.i;
                u.habits.back().first = day;
                b.fresh++;
            }
            Habit &p = u.habits[pos];
            if (p.last == day)
                return -3;
            b.n++;
            b.mass += r.y;
            int gap = day - p.last, steps = u.active - p.active;
            p.prior = p.last;
            p.last = day;
            p.count++;
            p.previous = p.latest;
            p.latest = r.y;
            p.sum += r.y;
            p.squares += r.y * r.y;
            p.peak = std::max(p.peak, r.y);
            p.weekday[day % 7] += r.y;
            p.weekday_n[day % 7]++;
            if (gap > 1 || p.count == 1) {
                p.streak = 0;
                p.runs++;
            }
            p.streak++;
            p.active_short = p.active_short * decay[steps][0] + r.y;
            p.active_long = p.active_long * decay[steps][2] + r.y;
            p.ema = (u.active == 1) ? r.y : (p.ema * ema_decay[steps] + r.y / 7);
            p.active = u.active;
            p.recent = (gap >= 32 ? 0u : p.recent << gap) | 1u;
            for (int h = 0; h < H; h++)
                p.trace[h].update(decay[gap][h], r.y);
        }
        for (auto &b : community) {
            if (b.n && b.first < 0)
                b.first = day;
            for (int j = 0; j < H; j++) {
                b.reach[j] = b.reach[j] * decay[1][j] + b.n;
                b.newcomers[j] = b.newcomers[j] * decay[1][j] + b.fresh;
                b.volume[j] = b.volume[j] * decay[1][j] + b.mass;
            }
            b.last_n = b.n;
            b.n = b.fresh = 0;
            b.mass = 0;
        }
        std::sort(popular.begin(), popular.end(), [&](int i, int j) {
            float a = community[i].volume[1], b = community[j].volume[1];
            return a != b ? a > b : i < j;
        });
        day++;
        return 0;
    }
    struct Pick {
        float score;
        int item;
    };
    void rank(int uid, int k, uint16_t *items, float *x, int columns) const {
        const User &u = users[uid];
        std::array<Pick, N> pool;
        int size = 0;
        float total_pop = 0;
        for (auto &b : community)
            total_pop += b.volume[1];
        auto pop = [&](int i) { return ratio(community[i].volume[1], total_pop); };
        float normal[H] = {};
        for (int h = 0; h < H; h++)
            normal[h] = 1.f / (u.activity[h] * decay[day - 1 - u.last][h] + .25f);
        for (auto &p : u.habits) {
            float score = .09f * pop(p.item);
            const float mix[H] = {.22f, .30f, .26f, .15f, .07f};
            auto &a = decay[day - 1 - p.last];
            for (int h = 0; h < H; h++) {
                auto &m = p.trace[h];
                score +=
                    mix[h] * a[h] * normal[h] * (.68f * m.share + .22f * m.root + .10f * m.days);
            }
            pool[size++] = {score, p.item};
        }
        int added = 0;
        for (int i : popular) {
            if (index[uid * N + i] < 0) {
                pool[size++] = {.09f * pop(i), i};
                if (++added == k)
                    break;
            }
        }
        std::partial_sort(pool.begin(), pool.begin() + k, pool.begin() + size,
                          [](const Pick &a, const Pick &b) {
                              return a.score != b.score ? a.score > b.score : a.item < b.item;
                          });
        for (int r = 0; r < k; r++) {
            const int i = pool[r].item;
            items[r] = i;
            int pos = index[uid * N + i];
            static const Habit empty;
            const Habit &p = pos >= 0 ? u.habits[pos] : empty;
            auto &b = community[i];
            int age = day - 1 - p.last;
            auto &a = decay[age];
            uint32_t recent = age >= 32 ? 0u : p.recent << age;
            int f = 0;
            auto *row = x + r * columns;
            auto add = [&](float v) {
                if (f < columns)
                    row[f] = v;
                f++;
            };
            add(pool[r].score);
            add(r);
            add(ratio(pool[r].score, pool[0].score));
            add(pool[0].score);
            add(u.active);
            add(u.labels);
            add(u.habits.size());
            add(day - u.first);
            add(day - u.last);
            add(u.latest_size);
            add(ratio(u.labels, u.active));
            add(ratio(u.active, day - u.first));
            add(p.count);
            add(p.sum);
            add(p.peak);
            add(ratio(p.sum, p.count));
            add(ratio(p.squares, p.sum));
            add(p.streak);
            add(p.runs);
            add(ratio(p.count, u.active));
            add(ratio(p.sum, u.active));
            add(p.count ? age : D);
            add(p.count ? day - p.first : D);
            add(p.prior >= 0 ? p.last - p.prior : D);
            add(p.latest);
            add(p.previous);
            int gap = u.active - p.active;
            add(p.count ? gap : D);
            add(p.active_short * decay[gap][0]);
            add(p.active_long * decay[gap][2]);
            add(p.ema * ema_decay[gap]);
            add(__builtin_popcount(recent & 7u));
            add(__builtin_popcount(recent & 127u));
            add(__builtin_popcount(recent & 16383u));
            add(__builtin_popcount(recent));
            add((recent >> 6) & 1);
            add(__builtin_popcount(recent & 0x8102040u));
            add(p.weekday_n[day % 7]);
            add(p.weekday[day % 7]);
            add(ratio(p.weekday[day % 7], u.wd[day % 7]));
            add(ratio(p.weekday[day % 7], p.sum));
            for (int h = 0; h < H; h++) {
                auto &m = p.trace[h];
                float act = u.activity[h] * decay[day - 1 - u.last][h];
                add(act);
                add(ratio(u.variety[h], u.activity[h]));
                add(m.days * a[h]);
                add(m.share * a[h]);
                add(ratio(m.days * a[h], act));
                add(ratio(m.root * a[h], act));
                add(ratio(m.share * a[h], act));
            }
            add(pop(i));
            add(b.last_n);
            add(day - b.first);
            for (int j : {0, 1, 3}) {
                add(b.reach[j]);
                add(b.newcomers[j]);
                add(ratio(b.newcomers[j], b.reach[j]));
                add(ratio(b.volume[j], b.reach[j]));
            }
            add(ratio(b.reach[0], b.reach[2]));
            add(ratio(b.reach[1], b.reach[4]));
            add(ratio(b.newcomers[0], b.newcomers[2]));
            add(ratio(b.newcomers[1], b.newcomers[4]));
            // Smooth conditional co-use over the other top communities in this profile.
            float weighted = 0, norm = 0, affinity = 0, best = 0, last = 0, last_norm = 0;
            for (int z = 0; z < k; z++) {
                int other = pool[z].item;
                int q = index[uid * N + other];
                if (q < 0 || other == i)
                    continue;
                const auto &src = u.habits[q];
                float w = pool[z].score;
                float cond = co[other * N + i] / (community[other].reach[3] + 20.f);
                weighted += w * cond;
                norm += w;
                float inverse = co[i * N + other] / (b.reach[3] + 20.f);
                affinity += w * inverse;
                best = std::max(best, cond);
                if (src.last == u.last) {
                    last += src.latest * cond;
                    last_norm += src.latest;
                }
            }
            add(ratio(weighted, norm));
            add(ratio(affinity, norm));
            add(best);
            add(ratio(last, last_norm));
            add(ratio(weighted, norm * pop(i)));
            add(ratio(p.count, day - p.first));
            add(ratio(p.count, p.runs));
            add(ratio(age * p.count, day - p.first));
            add(p.latest * (p.last == u.last));
            add((recent >> 1) & 1u);
            add(ratio(b.last_n, b.reach[1]));
            add(ratio(b.last_n, b.reach[3]));
            add(ratio(b.volume[0], b.volume[3]));
            add(ratio(b.volume[1], b.volume[2]));
            if (f != columns)
                row[0] = NAN;
        }
    }
};
} // namespace
extern "C" {
void *create(int n) { return new Forecast(n); }
void destroy(Forecast *m) { delete m; }
int observe(Forecast *m, const Row *r, int n, int t) { return m->observe(r, n, t); }
int rank_users(const Forecast *m, int t, const uint16_t *users, int n, int k, uint16_t *items,
               float *x, int cols) {
    if (k < 10 || k > N || cols <= 0 || (m->ts && t != m->ts + DAY))
        return -1;
    for (int j = 0; j < n; j++) {
        if (users[j] >= m->users.size())
            return -2;
        m->rank(users[j], k, items + j * k, x + j * k * cols, cols);
    }
    return 0;
}
}
