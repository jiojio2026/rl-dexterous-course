import { Link } from "react-router"

export function NotFound() {
  return (
    <div className="mx-auto max-w-md space-y-4 py-16 text-center">
      <h1 className="m-0 text-2xl font-semibold text-foreground">找不到这一页</h1>
      <p className="m-0 text-sm text-muted-foreground">路径可能拼错了，或者这节课还没有登记到课程目录里。</p>
      <Link
        to="/"
        className="inline-block rounded-md border bg-sunken px-4 py-2 text-sm font-medium text-foreground no-underline hover:bg-muted"
      >
        返回首页
      </Link>
    </div>
  )
}
