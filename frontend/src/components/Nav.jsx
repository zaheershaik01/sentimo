import { useEffect, useState } from 'react'
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom'
import { LogOut, Menu, X } from 'lucide-react'
import { useAuth } from '../auth'

export function Logo() {
  return (
    <Link to="/" className="logo">
      <img src="/favicon.svg" alt="" width="34" height="34" />
      <span>Sentimo</span>
    </Link>
  )
}

export default function Nav() {
  const { user, logout } = useAuth()
  const [open, setOpen] = useState(false)
  const navigate = useNavigate()
  const { pathname } = useLocation()

  useEffect(() => setOpen(false), [pathname])

  return (
    <header className="nav-wrap">
      <nav className="nav">
        <Logo />
        <button className="nav-toggle" onClick={() => setOpen(!open)} aria-label="Menu">
          {open ? <X size={22} /> : <Menu size={22} />}
        </button>
        <div className={`nav-links ${open ? 'open' : ''}`}>
          {!user && <a href="/#how">How it works</a>}
          {!user && <a href="/#model">Model</a>}
          {user && <NavLink to="/app">Analyse</NavLink>}
          {user?.role === 'admin' && <NavLink to="/admin">Approvals</NavLink>}
          {user ? (
            <div className="nav-user">
              <span className="avatar">{user.username[0].toUpperCase()}</span>
              <span className="nav-name">{user.username}</span>
              <button className="btn btn-ghost btn-sm" onClick={() => { logout(); navigate('/') }}>
                <LogOut size={16} /> Sign out
              </button>
            </div>
          ) : (
            <div className="nav-cta">
              <Link to="/login" className="btn btn-ghost btn-sm">Sign in</Link>
              <Link to="/register" className="btn btn-primary btn-sm">Get started</Link>
            </div>
          )}
        </div>
      </nav>
    </header>
  )
}
