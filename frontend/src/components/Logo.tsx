import { Link } from "react-router";

export default function Logo() {
  return (
    <Link to="/" className="logo">
      <img src="/favicon.svg" alt="" width="30" height="30" />
      Kanakku
    </Link>
  );
}
