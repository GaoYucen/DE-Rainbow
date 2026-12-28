// Dual-candidate feature extractor for UDSTA (top-ku by utility U top-kd by distance).
// Supports both homogeneous (pre-sorted) and heterogeneous (direct-scan) cost rates.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
using namespace std;

extern "C" int extract_dual(
    int m, int n, int ku, int kd,
    const double *dist, const double *p, const double *u_mat,
    const int *ord_u, const int *ord_d,
    const double *beta, const int *pos, const int *rc,
    const unsigned char *used, int assigned,
    int *pairs, float *out_f
) {
  int rem_cap = 0;
  for (int w = 0; w < m; w++)
    rem_cap += rc[w];
  int rem_tasks = n - assigned;
  double cap_ratio = double(rem_cap) / double(max(1, rem_tasks));
  const bool fast = (u_mat != nullptr && ord_u != nullptr && ord_d != nullptr);

  int cnt = 0;
  vector<int> cands;
  cands.reserve(ku + kd);
  vector<pair<double, int>> tmp_u, tmp_d;

  auto util_at = [&](int src, int j, double bw) -> double {
    return fast ? u_mat[src * n + j] : (p[j] - bw * dist[src * n + j]);
  };

  for (int w = 0; w < m; w++) {
    if (rc[w] <= 0)
      continue;
    int s = pos[w];
    double bw = beta[w];
    cands.clear();
    double best_u = 0.0;
    double min_c = 1e9;
    const double *drow = dist + s * n;

    if (fast) {
      const int *ru = ord_u + s * n;
      const double *urow = u_mat + s * n;
      for (int r = 0; r < n && (int)cands.size() < ku; r++) {
        int j = ru[r];
        double uv = urow[j];
        if (uv <= 0.0)
          break;
        if (!used[j]) {
          if (cands.empty())
            best_u = uv;
          cands.push_back(j);
        }
      }
      if (cands.empty())
        continue;
      const int *rd = ord_d + s * n;
      int added_d = 0;
      for (int r = 0; r < n && added_d < kd; r++) {
        int j = rd[r];
        double uv = urow[j];
        if (uv <= 0.0)
          break;
        if (!used[j]) {
          double cv = p[j] - uv;
          if (cv < min_c)
            min_c = cv;
          if (find(cands.begin(), cands.end(), j) == cands.end())
            cands.push_back(j);
          added_d++;
        }
      }
    } else {
      tmp_u.clear();
      tmp_d.clear();
      for (int j = 0; j < n; j++) {
        if (used[j])
          continue;
        double uv = p[j] - bw * drow[j];
        if (uv > 0.0) {
          tmp_u.push_back({-uv, j});
          tmp_d.push_back({drow[j], j});
        }
      }
      if (tmp_u.empty())
        continue;
      int lim_u = min(ku, (int)tmp_u.size());
      partial_sort(tmp_u.begin(), tmp_u.begin() + lim_u, tmp_u.end());
      best_u = -tmp_u[0].first;
      for (int i = 0; i < lim_u; i++)
        cands.push_back(tmp_u[i].second);
      int lim_d = min(kd, (int)tmp_d.size());
      partial_sort(tmp_d.begin(), tmp_d.begin() + lim_d, tmp_d.end());
      for (int i = 0; i < lim_d; i++) {
        int j = tmp_d[i].second;
        double cv = bw * drow[j];
        if (cv < min_c)
          min_c = cv;
        if (find(cands.begin(), cands.end(), j) == cands.end())
          cands.push_back(j);
      }
    }

    if (min_c > 1e8)
      min_c = p[cands[0]] - util_at(s, cands[0], bw);

    int rcw = rc[w];
    for (int j : cands) {
      double uv = util_at(s, j, bw);
      double pv = p[j];
      double cv = pv - uv;
      double dv = drow[j];
      double nu1 = 0.0, nu2 = 0.0, nu3 = 0.0;
      double nc1 = 0.0, ndu1 = 0.0, chain = 0.0;
      int local_deg = 0;

      if (rcw > 1) {
        if (fast) {
          const int *rju = ord_u + j * n;
          const double *ujr = u_mat + j * n;
          int f = 0;
          for (int r = 0; r < n && f < 3; r++) {
            int j2 = rju[r];
            if (j2 == j || used[j2])
              continue;
            double u2 = ujr[j2];
            if (u2 <= 0.0)
              break;
            if (f == 0)
              nu1 = u2;
            else if (f == 1)
              nu2 = u2;
            else
              nu3 = u2;
            f++;
          }
          const int *rjd = ord_d + j * n;
          const double *djr = dist + j * n;
          bool got_d1 = false;
          for (int r = 0; r < n; r++) {
            int j2 = rjd[r];
            if (j2 == j || used[j2])
              continue;
            double u2 = ujr[j2];
            if (u2 <= 0.0)
              break;
            if (!got_d1) {
              nc1 = p[j2] - u2;
              ndu1 = u2;
              got_d1 = true;
            }
            if (djr[j2] < 40.0)
              local_deg++;
            else
              break;
          }
          int cur = j, prev1 = -1, prev2 = -1;
          int steps = min(rcw - 1, 4);
          for (int st = 0; st < steps; st++) {
            const int *rcd = ord_d + cur * n;
            const double *ucur = u_mat + cur * n;
            int nxt = -1;
            for (int r = 0; r < n; r++) {
              int j2 = rcd[r];
              if (j2 == j || j2 == cur || j2 == prev1 || j2 == prev2 ||
                  used[j2])
                continue;
              if (ucur[j2] <= 0.0)
                break;
              nxt = j2;
              chain += ucur[j2];
              break;
            }
            if (nxt < 0)
              break;
            prev2 = prev1;
            prev1 = cur;
            cur = nxt;
          }
        } else {
          const double *djr = dist + j * n;
          double best_d = 1e18;
          for (int j2 = 0; j2 < n; j2++) {
            if (j2 == j || used[j2])
              continue;
            double u2 = p[j2] - bw * djr[j2];
            if (u2 <= 0.0)
              continue;
            if (u2 > nu1) {
              nu3 = nu2;
              nu2 = nu1;
              nu1 = u2;
            } else if (u2 > nu2) {
              nu3 = nu2;
              nu2 = u2;
            } else if (u2 > nu3) {
              nu3 = u2;
            }
            if (djr[j2] < 40.0)
              local_deg++;
            if (djr[j2] < best_d) {
              best_d = djr[j2];
              nc1 = bw * djr[j2];
              ndu1 = u2;
            }
          }
          int cur = j, prev1 = -1, prev2 = -1;
          int steps = min(rcw - 1, 4);
          for (int st = 0; st < steps; st++) {
            const double *dcur = dist + cur * n;
            int nxt = -1;
            double nd = 1e18, nu = 0.0;
            for (int j2 = 0; j2 < n; j2++) {
              if (j2 == j || j2 == cur || j2 == prev1 || j2 == prev2 ||
                  used[j2])
                continue;
              double u2 = p[j2] - bw * dcur[j2];
              if (u2 > 0.0 && dcur[j2] < nd) {
                nd = dcur[j2];
                nu = u2;
                nxt = j2;
              }
            }
            if (nxt < 0)
              break;
            chain += nu;
            prev2 = prev1;
            prev1 = cur;
            cur = nxt;
          }
        }
      }

      pairs[cnt * 2] = w;
      pairs[cnt * 2 + 1] = j;
      float *f = out_f + cnt * 20;
      f[0] = float(uv / 10.0);
      f[1] = float(pv / 10.0);
      f[2] = float(cv / 10.0);
      f[3] = float(dv / 100.0);
      f[4] = float(uv / max(pv, 1e-6));
      f[5] = float(uv / (cv + 0.5));
      f[6] = float((uv - best_u) / 10.0);
      f[7] = float((cv - min_c) / 10.0);
      f[8] = float(rcw / 15.0);
      f[9] = float(cap_ratio);
      f[10] = float(rem_cap / 1000.0);
      f[11] = float(rem_tasks / 1000.0);
      f[12] = float(local_deg / 20.0);
      f[13] = float(nu1 / 10.0);
      f[14] = float(nu2 / 10.0);
      f[15] = float(nu3 / 10.0);
      f[16] = float(nc1 / 10.0);
      f[17] = float(ndu1 / 10.0);
      f[18] = float(chain / 50.0);
      f[19] = float((uv + nu1) / 20.0);
      cnt++;
    }
  }
  return cnt;
}

struct BeamNode {
  double acc;
  int cur;
  int vis[5];
  int len;
};

static double beam_future_fast(
    int n, int start_j, int steps, int beam_w,
    const double *u_mat, const int *ord_u, const int *ord_d,
    const unsigned char *used
) {
  if (steps <= 0)
    return 0.0;
  BeamNode states[4];
  int n_states = 1;
  states[0].acc = 0.0;
  states[0].cur = start_j;
  states[0].vis[0] = start_j;
  states[0].len = 1;
  double best_u = 0.0;

  BeamNode nxt[24];
  for (int st = 0; st < steps; st++) {
    int n_nxt = 0;
    for (int si = 0; si < n_states; si++) {
      const BeamNode &bn = states[si];
      int cur = bn.cur;
      const double *urow = u_mat + cur * n;
      const int *ru = ord_u + cur * n;
      const int *rd = ord_d + cur * n;
      int cands[6];
      int nc = 0;

      auto in_vis = [&](int j2) -> bool {
        for (int k = 0; k < bn.len; k++)
          if (bn.vis[k] == j2)
            return true;
        return false;
      };

      for (int r = 0; r < n && nc < 3; r++) {
        int j2 = ru[r];
        if (urow[j2] <= 0.0)
          break;
        if (!used[j2] && !in_vis(j2))
          cands[nc++] = j2;
      }
      int added_d = 0;
      for (int r = 0; r < n && added_d < 3; r++) {
        int j2 = rd[r];
        if (urow[j2] <= 0.0)
          break;
        if (!used[j2] && !in_vis(j2)) {
          bool dup = false;
          for (int k = 0; k < nc; k++)
            if (cands[k] == j2)
              dup = true;
          if (!dup)
            cands[nc++] = j2;
          added_d++;
        }
      }
      for (int ci = 0; ci < nc; ci++) {
        int j2 = cands[ci];
        double nu = bn.acc + urow[j2];
        if (nu > best_u)
          best_u = nu;
        if (n_nxt < 24) {
          BeamNode &out = nxt[n_nxt++];
          out.acc = nu;
          out.cur = j2;
          out.len = bn.len;
          for (int k = 0; k < bn.len; k++)
            out.vis[k] = bn.vis[k];
          if (out.len < 5)
            out.vis[out.len++] = j2;
        }
      }
    }
    if (n_nxt == 0)
      break;
    sort(nxt, nxt + n_nxt,
         [](const BeamNode &a, const BeamNode &b) { return a.acc > b.acc; });
    n_states = min(beam_w, n_nxt);
    for (int i = 0; i < n_states; i++)
      states[i] = nxt[i];
  }
  return best_u;
}

extern "C" int extract_beam(
    int m, int n, int ku, int kd, int horizon, int beam_w,
    const double *dist, const double *p, const double *u_mat,
    const int *ord_u, const int *ord_d,
    const double *beta, const int *pos, const int *rc,
    const unsigned char *used, int assigned,
    int *pairs, float *out_f
) {
  int cnt = extract_dual(
      m, n, ku, kd, dist, p, u_mat, ord_u, ord_d,
      beta, pos, rc, used, assigned, pairs, out_f
  );
  if (u_mat == nullptr || ord_u == nullptr || ord_d == nullptr || horizon <= 0)
    return cnt;
  int bw = max(1, min(beam_w, 4));
  for (int idx = 0; idx < cnt; idx++) {
    int w = pairs[idx * 2];
    int j = pairs[idx * 2 + 1];
    int s = pos[w];
    int steps = min(rc[w] - 1, min(horizon, 4));
    double uv = u_mat[s * n + j];
    double fut = beam_future_fast(n, j, steps, bw, u_mat, ord_u, ord_d, used);
    float *f = out_f + idx * 20;
    f[18] = float(fut / 20.0);
    f[19] = float((uv + fut) / 25.0);
  }
  return cnt;
}
