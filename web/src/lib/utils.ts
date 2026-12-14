import { HIGH, LOW } from "./constants";

export const pct = (x: number) => `${Math.round(x * 100)}%`;

export function tone(conf: number): "teal" | "amber" | "brick" {
  return conf >= HIGH ? "teal" : conf >= LOW ? "amber" : "brick";
}

export function ms(x: number) {
  return x >= 1000 ? `${(x / 1000).toFixed(1)} s` : `${Math.round(x)} ms`;
}
